REQ: REQ-ECO-004, REQ-ECO-005

# ADR-0031 M2-C 对话助手闭环、硬件选型/远端部署绑定、嵌入卡片与延迟深链

- 状态：Accepted (M2-C)（2026-12-27）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/{chat,workspace}.py`、`src/ftflow/agent/{tools,planner}.py`、`src/ftflow/api/{app,routes_chat}.py`、`src/ftflow/cli/main.py`、`tests/{test_chat_contract,test_chat_store,test_agent_tools_chat,test_chat_backends,test_chat_job_report,test_api_chat,test_api_chat_sse}.py`（按任务更新/扩展，可增补 `tests/test_m2c_*.py`）、`web/src/lib/{m2c_helpers,api,chat}.ts`（`m2c_helpers.ts` 新建）、`web/src/components/{ChatDataUploadCard,ChatActionCards,ChatView}.tsx`（前两者新建）、`web/src/{App.tsx,styles.css}`、`web/scripts/check_m2c_chat.mjs`（新建）
- 冻结文件（相对 `ab41cd7` 零改动）：`pyproject.toml`、`uv.lock`（35 包）、`web/package.json`、`web/pnpm-lock.yaml`、`src/ftflow/core/assets/tutorial/raw.jsonl`、`src/ftflow/core/spec.py`、`tests/golden/project_schema.json`、`src/ftflow/adapters/container.py`、`src/ftflow/core/settings.py`、`src/ftflow/core/importer.py`、`src/ftflow/core/data_workbench.py`、`src/ftflow/core/models.py`、`src/ftflow/core/model_pull.py`、`src/ftflow/agent/dataset_hub.py`、`src/ftflow/api/{routes_projects,routes_ops,routes_data,routes_models,routes_targets,routes_export,routes_playground}.py`、`web/src/components/{DataLabPanel,SynthDataWizard,PublicDatasetPanel,DataReports,ModelConfigPanel,ModelCatalogModal,ModelPullCard,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView}.tsx`、`AGENTS.md`（已占 388 行 / 32,559 字节，距 32,768 字节上限仅余 209 字节，本里程碑禁改）
- 相关：`docs/spec/prd-v1.0.md §6.4`（行 160–161：`REQ-ECO-004`、`REQ-ECO-005`）、`§11`（行 304）、`§12.2`（行 363–364）；`AGENTS.md` §0.1–§0.2、§2.1–§2.6（R1–R4/R11/R12）、§3.1–§3.5、§4 #2–#4/#8/#11、§5.1–§5.2、§6.0、§6.3、§6.6；ADR-0014（`chat.db`）、ADR-0015（`/task/brief`）、ADR-0016（`LlmChatBackend`）、ADR-0017（对话改码）、ADR-0021（统一退出码）、ADR-0025~0030

## 背景

M1-A~E 与 M2-A/B 已完成数据工作台、双源模型拉取、公开数据集 Hub、两阶段合成蒸馏、监控自愈与评测导出 GUI，但核对 `ab41cd7` 实测代码后，`REQ-ECO-004` 与 `REQ-ECO-005` 仍存在以下 5 类结构性断点：

1. **`DONE` 状态锁死与 SSE 终态回放缺陷**：
   - `src/ftflow/core/chat.py:54` 将 `MESSAGE_CLOSED_STATES` 设为 `frozenset({ConversationState.DONE, ConversationState.CANCELLED})`，`:116-130` 的 `LEGAL_TRANSITIONS` 无 `done` 出边，导致训练完成后发起评测、试聊、导出或新一轮迭代均返回码 `31` / HTTP `409`。
   - `src/ftflow/api/routes_chat.py:128-132` 的 `_collect_chat_events` 以历史事件是否含 `to_state in CHAT_TERMINAL_STATES` 判定 `terminal`，一旦会话从 `done`（或 `failed`）重开为 `clarifying`，历史重放会误把流立刻关闭。
   - `web/src/components/ChatView.tsx:572` 在终态跳过订阅，`:659` 的 `sendText` 仅检查 `stateRef.current === "failed"`，从 `done` 继续对话时不会重置事件流。
2. **强制索要本地 `data_path`、缺新手默认验收与窄模型正则**：
   - `src/ftflow/agent/planner.py:106-119,171-177` 仅接受本地文件路径作为 `SLOT_DATA_PATH`，无「没有数据/造数据/搜数据/上传数据」分流状态与默认新手验收。
   - `src/ftflow/agent/planner.py:187-189` 的 `_MODEL_TOKEN` 仅匹配 `qwen|llama|mistral`，漏识别 `deepseek`/`gemma`/`glm`/`yi`/`phi`/`baichuan`/`internlm`/`minicpm` 及 `"auto"`。
3. **硬编码 `qlora`/`local` 与工具注册表断链**：
   - `src/ftflow/agent/planner.py:2278` 在 `draft_spec_mapping` 硬编码 `"method": "qlora"`；`src/ftflow/agent/tools.py:816-824` 的 `_code_generate` 未向 `workspace.new_project` 透传 `method`/`auto_method`/`target`；`src/ftflow/core/workspace.py:180-186` 的 `NewProjectOptions` 缺 `target` 字段。
   - `src/ftflow/agent/tools.py:1487-1581` 未注册 `selector.recommend`、`target.list`、`eval.run`、`model.export`、`playground.status`；`src/ftflow/agent/planner.py:1556-1645` 的 `_run_staging_chain` 未调用选型器。
   - `src/ftflow/core/chat.py:1317-1348` 的 `_create_deploy_card` 硬编码 `target="local"` 与 `scope_key=f"deploy:{project}:local"`，不支持读 `project.yaml` 的 `training.target`、远端预检或审批前切换目标机。
4. **`LlmChatBackend` 确认死循环、幽灵简报卡与动作漏接**：
   - `src/ftflow/agent/planner.py:131-137` 的 `LLM_INTENTS` 缺 `INTENT_EDIT`；`:943-962` 的 `LlmChatBackend.turn` 未在调 LLM 前检查 `_edit_intent_turn`（对比 `RuleChatBackend.turn` `:732-734`）。
   - `src/ftflow/agent/planner.py:987-1015` 的 `_resolve_llm` 只要 `not gaps` 就无条件附带 `BRIEF_KEY`，导致 `BRIEFING` 态下纯确认回复触发 `:2349-2353` 的 `BRIEF_KEY not in turn.slot_updates` 守卫失败并反复重发简报卡（无限循环），同时在 `STAGING`/`RUNNING`/`DONE` 态也会误发简报卡。
   - `src/ftflow/agent/planner.py:2336-2360` 仅接线 `ACTION_SPEC_FIELD`、`ACTION_CODE_EDIT`、`ACTION_STATUS`、`ACTION_CONFIRM_BRIEF`、`ACTION_STOP`，未接线 `ACTION_LOGS`、`ACTION_DIAGNOSE` 以及目标/评测/导出/试聊/重开动作；`:1689-1701` 的 `_approved_card` 仅判断 `(payload_action == ACTION_STOP) == (action == ACTION_STOP)`，当未来引入 `eval`/`export` 卡时会被起训逻辑误匹配。
5. **缺少建工程前上传端点、结构化卡片与延迟深链**：
   - `src/ftflow/api/routes_chat.py:252-269` 的 `GET /api/conversations/{cid}` 仅返回 `approvals: {aid: status}`，缺审批详情（`payload`/`kind`/`expires_at`）与目标机列表，也无 `POST /api/conversations/{cid}/uploads`。
   - `src/ftflow/core/chat.py:178-181` 的 `TextContent` 与 `:233-245` 的 `TrainReportContent` 无可选 `cards`/`links` 字段；`web/src/components/ChatView.tsx:379-385` 只渲染纯文本气泡，`web/src/App.tsx:460-488` 的 `[selected]`/`[view]` cleanup 会清掉跨视图跳入的 `logTarget`/`seriesTarget`。

## 决策

```mermaid
stateDiagram-v2
    [*] --> drafting : "#1 create"
    drafting --> clarifying : "#2 task.analyze 缺槽位或选分流"
    drafting --> briefing : "#2b 一次给全五项"
    clarifying --> briefing : "#3 必填齐全含默认验收"
    briefing --> clarifying : "#4 reject 或改需求"
    briefing --> approved : "#5 approve 简报卡"
    approved --> staging : "#6 code.generate 和 staging 链"
    staging --> briefing : "#7 staging 失败回退"
    staging --> running : "#8 deploy 起训"
    running --> done : "#9 Job succeeded"
    running --> failed : "#10 Job failed 已诊断"
    running --> cancelled : "#11 train.stop"
    clarifying --> cancelled : "#12 用户放弃"
    failed --> clarifying : "#13 失败后补充输入"
    done --> clarifying : "#14 显式重开新迭代"
    done --> done : "原位后置动作 eval playground export logs diagnose status spec_field code_edit code_apply"
    cancelled --> [*]
```

*图 1：`ConversationState` 生命周期与 `DONE` 解锁后置动作（触发：`REQ-ECO-004` / `ADR-0031` / `AGENTS.md §6.3`；边 #14 仅用于显式新迭代，原位后置动作不离开 `DONE` 且不覆写训练主 `conversations.job_id`；全部既有 `running -> done` 审计行保留）。*

```mermaid
sequenceDiagram
    participant U as 用户 / ChatView
    participant API as FastAPI routes_chat
    participant PL as agent.planner
    participant TL as agent.tools (L1-L3)
    participant DB as core.chat (chat.db)
    participant APP as Web App.tsx

    U->>API: POST /conversations/{cid}/uploads (可选建工程前上传)
    API-->>U: staging 路径 + importer.preview_upload 摘要
    U->>API: POST /conversations/{cid}/messages (目标或无数据分流)
    API->>PL: run_planner_turn (先 _edit_intent_turn 再 LLM/Rule)
    PL->>DB: 落消息 (cards/links 省略 None 保向后兼容)
    U->>API: 确认简报 (LLM BRIEFING 无 BRIEF_KEY)
    API->>PL: run_decision_consequences (approve brief)
    PL->>TL: code.generate -> data.import (按策略可跳过) -> data.profile -> selector.recommend
    PL->>DB: chat.transition(staging) + _create_deploy_card(training.target)
    U->>API: POST /approvals/{aid} (可选 target 覆盖 + 预检校验)
    API->>DB: decide_approval (单事务原子合并 payload_updates 并置 approved)
    API->>TL: train.deploy (匹配 action=None/train)
    PL->>DB: transition(running -> done) + TrainReportContent(links)
    U->>API: DONE 态发 eval/playground/export/logs/diagnose
    API->>TL: 原位执行或出 L3 卡片 (不改 conversations.job_id)
    U->>APP: 点击卡片 button 深链
    APP->>APP: 切 view/selected/mode -> pendingDeepLink effect 延后于 [selected] 和 [view]
```

*图 2：建工程前上传/无数据分流、LLM 确认修复、staging 选型、远端目标审批覆写（单事务原子合并 `payload_updates`）、`DONE` 后置动作与 `App.tsx` 延迟深链时序（触发：`REQ-ECO-004`、`REQ-ECO-005` / `ADR-0031`）。*

### D1：Zero-DDL 向后兼容扩展（`chat.db`）

- **冻结 SQLite DDL `CHECK` 约束**：`src/ftflow/core/chat.py:344-428` 中 `ConversationState`、`ConversationStage`、`MessageRole`、`MessageType`、`ApprovalKind`、`EVENT_*` 的集合与表结构保持逐字不变，老库无需迁移。
- **消息结构化卡片与深链扩展**：
  - 定义严格 Pydantic 模型 `DeepLink`、`CardAction`、`ChatCard`（继承 `Strict`，`extra="forbid"`）：
    - `DeepLink` 校验 `view` 白名单（`"home" | "workspace" | "playground" | "chat" | "doctor"`）、可选 `project`（符合 `PROJECT_NAME_PATTERN`）、`step`（`"step-1".."step-5"` 或 `None`）、`subview`（`"data_lab" | "synth" | "public_hub" | "model_config" | "recommend" | "eval" | "export" | "code" | "logs" | "series" | None`）、`job_id`（正则 `^[A-Za-z0-9._-]{1,64}$`）、`report_ref`（`max_length=256`，严格相对路径字符白名单正则 `^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$` 且逐段拒绝 `..` 与 `.`，从根源排除前导 `/`、`%2e`/`:`/`\`/空白及控制字符，强于仅拉黑 `javascript:`）、`label`（`max_length=40`）。
    - `CardAction` 校验 `id`（`max_length=48`）、`label`（`max_length=24`）、`kind` 白名单（`"send_message" | "deep_link" | "open_upload" | "reopen"`），并加跨字段 `@model_validator(mode="after")`：`send_message` 必填非空 `text`（`max_length=500`），`deep_link` 必填非空 `link`。
    - `ChatCard` 校验 `kind` 白名单（`"upload_data" | "data_branch" | "selector_summary" | "target_picker" | "post_train" | "export_summary" | "eval_summary" | "playground_status" | "logs_excerpt" | "diagnose_summary"`）、`title`（`max_length=80`）、`summary`（`max_length=300`）、`payload`（键数 `<= 32`、嵌套深度 `<= 4`、序列化 JSON 字节数 `<= 16_384`）、`actions: list[CardAction]`（`max_length=8`）、`links: list[DeepLink]`（`max_length=8`）。
  - 扩展 `TextContent`（`:178-181`）增补 `cards: list[ChatCard] | None = Field(default=None, max_length=8)`、`links: list[DeepLink] | None = Field(default=None, max_length=12)`；扩展 `TrainReportContent`（`:233-245`）增补 `links: list[DeepLink] | None = Field(default=None, max_length=12)`。
  - **自定义 `@model_serializer(mode="wrap")` 省略 `None` 字段**：保证 `TextContent(text="x").model_dump(mode="json") == {"text": "x"}` 与既有测试断言零破坏：`tests/test_chat_contract.py:174`、`tests/test_chat_store.py:96,217`、`tests/test_api_chat.py:380`、`tests/test_api_chat_sse.py:106`（且 `MessageView` 外层字段集合严格维持 `{"seq", "role", "type", "content", "refs", "ts"}`）。
- **详情接口唯一规范 JSON Schema（向后兼容增补）**：`GET /api/conversations/{cid}`（`routes_chat.py:252-269`）逐字保留 `"approvals": {aid: status}`，新增且锁定唯一形状：
  - `"approval_details": dict[str, dict[str, Any]]`：`{aid: scrub_obj(root, record.model_dump(mode="json"))}`（以 `approval_id` 为键，含 `kind`/`status`/`payload`/`expires_at`/`decided_at`/`decided_by` 等脱敏字段）；
  - `"targets": list[dict[str, Any]]`：首项固定为 `{"alias": "local", "label": "本机", "kind": "local", ...}`，其后按别名排序追加已登记远端目标（对齐 `routes_targets.py:59-63` `_public_target`，显式 `pop("key", None)` 剥离 SSH 私钥路径，并可选附带缓存硬件摘要）；与 `target.list` 工具输出形状完全一致；
  - `"last_event_seq": int`（`>= 0`）：经 `chat.latest_event_seq(root, cid)` 读取当前会话 `chat_events.seq` 最大值（无事件返回 `0`），供前端建流时跳过历史已回放终态帧。

### D2：`DONE` 解锁与训后生命周期（`REQ-ECO-004`）

- **状态守卫调整（`src/ftflow/core/chat.py:54-60, 509`）**：
  - `MESSAGE_CLOSED_STATES = frozenset({ConversationState.CANCELLED})`（放行 `DONE` 与 `FAILED` 接收用户消息），并同步更新 `ensure_message_open` docstring（`:509`：`done/cancelled` 改为 `cancelled`）。
  - `STREAM_TERMINAL_STATES = frozenset({ConversationState.DONE, ConversationState.FAILED, ConversationState.CANCELLED})` 与 `TERMINAL_STATES` 别名保持不变（收流口径不改，确保 `tests/test_api_chat_sse.py:127-154` 语义成立）。
- **新增合法迁移边 #14（`src/ftflow/core/chat.py:116-130`）**：
  - 加入 `(ConversationState.DONE, ConversationState.CLARIFYING)`，用于显式新迭代/子回合重开（`ACTION_REOPEN`），同时保留库内所有历史 `running -> done` 审计事件行。
  - `DONE -> RUNNING`、`BRIEFING -> RUNNING`、`CANCELLED -> CLARIFYING` 继续为非法迁移（抛 `EXIT_INVALID_STATE = 31`）。
- **原位后置动作不离态、不覆写主训练 Job**：
  - `DONE` 态下执行 `eval`、`playground`、`export`、`status`、`logs`、`diagnose`、`spec_field`、`code_edit`、`code_apply` 时保持 `conversation.state == "done"`。
  - 通过对话卡片发起的 `eval`/`export` 后台 Job **严禁**调用 `chat.set_job` 覆写 `conversations.job_id`（该列只存训练主 Job，`core/chat.py:353,1189-1194`），以免 `on_job_terminal` 误把评测/导出终态当训练终态回填；评测/导出 `job_id` 记入 `planner-state.json` 或卡片消息 `payload`/`links`。
- **修复 SSE 历史回放 `terminal` 误判（`src/ftflow/api/routes_chat.py:121-133` 与 `web/src/lib/chat.ts:141, 183-193`）**：
  - 服务端将 `terminal` 由 `any(row["event"] == EVENT_STATE_CHANGED and row["to_state"] in CHAT_TERMINAL_STATES for row in rows)` 改为基于 `current = chat.get_conversation(root, cid)` 的当前状态：`terminal = current.state in CHAT_TERMINAL_STATES`。重开后（当前为 `clarifying`）不再误关流；当当前态仍为 `done`/`failed`/`cancelled`（如 `test_api_chat_sse.py:127-154`），依然发出终态帧后自然关闭。
  - 前端 `openConversationEvents`（`web/src/lib/chat.ts:141, 183-193`）新增可选 `initialCursor?: number`（默认 `0`，直接作为 SSE 初始游标而非写死 `0`）与 `currentState?: string | null`（当调用方传入非终态 `currentState` 时，忽略历史重放的终态 `chat.state.changed` 帧，仅在实时事件 `seq > initialCursor` 时触发收流/回调 `onTerminal`）。`ChatView.tsx` 在打开/重载/恢复/重开会话时一律传入 `initialCursor: detail.last_event_seq` 与 `currentState: stateRef.current`，杜绝把历史 `running -> done` / `running -> failed` 帧回放覆盖已重开的 `clarifying` 会话。
- **前端重开流支持**：`web/src/lib/chat.ts` 与 `web/src/components/ChatView.tsx:659` 将 `wasFailed` 扩展为 `wasClosed = shouldReopenStream(stateRef.current)`（对 `"done"` 与 `"failed"` 为真），消息提交并 `reload()` 同步新 `last_event_seq` 后重置 `streamLost` 并递增 `streamEpoch` 以恢复订阅（`cancelled` 仍由服务端 `ensure_message_open` 返回码 `31`/HTTP `409`）。

**Pre-M2-C 测试契约显式对账表（Task 1 同步更新）**：

| 测试文件与行号 | 原断言（M2-C 前） | 更新后断言（ADR-0031 边 #14） |
| --- | --- | --- |
| `tests/test_chat_contract.py:54-94` | `CONTRACT_TRANSITIONS` 含 13 条边，不含 `("done", "clarifying")`；注释写「终态无出边」 | 扩至 14 条边，加入 `("done", "clarifying")`；保留 `validate_transition("done", "running")` 与 `validate_transition("briefing", "running")` 抛码 `31`，新增 `validate_transition("cancelled", "clarifying")` 抛码 `31` |
| `tests/test_chat_contract.py:364-392` | `MESSAGE_CLOSED_STATES == {DONE, CANCELLED}`；`for closed in ("done", "cancelled"):` 拒收消息 | `MESSAGE_CLOSED_STATES == {CANCELLED}`；`DONE` 与 `FAILED` 均通过 `ensure_message_open`，`CANCELLED` 仍抛 `EXIT_INVALID_STATE = 31` |
| `tests/test_chat_store.py:26-34` | `PATH_TO_STATE` 无 `"done"` 起点 | `PATH_TO_STATE` 补 `"done": ["clarifying", "briefing", "approved", "staging", "running", "done"]`，使 `test_every_legal_transition_appends_exactly_one_event` 自动覆盖 `done -> clarifying` |
| `tests/test_chat_store.py:153-159` | 走到 `done` 后 `chat.transition(root, cid, "clarifying")` 抛码 `31` | 改为验证 `chat.transition(root, cid, "running")` 在 `done` 下抛码 `31`、且 `cancelled -> clarifying` 抛码 `31`；保留 `done -> clarifying` 作为合法迁移动作并在事件表保留原 `running -> done` 历史行 |

### D3：无 `data_path` 分流、新手默认验收与扩展模型识别

- **既有 3 条测试锁逐字保全**：
  - `tests/test_chat_backends.py:72-82`（`test_req_m1_003_rule_backend_clarify_no_key`）：空槽位首轮（如 `"帮我微调一个自己的模型"`）仍把 `data_path` 作为首个缺口、回复含 `"数据文件在哪"`、问句 `<= 3` 且 `actions == ()`。
  - `tests/test_chat_backends.py:193-200`（`test_req_m1_003_rule_skip_rejected_on_required_slot`）：空槽位下裸答 `"跳过"` 仍被拒绝，回复含 `"不能跳过"` 与 `"数据文件在哪"`。
  - `tests/test_agent_tools_chat.py:197-208`（`test_req_m1_005_task_analyze_gaps_and_evidence`）：`gaps[0]` 仍为 `{"key": "data_path", "question": ..., "priority": "required"}` 且含 `evidence_refs`。
- **显式无数据短语分流（`SLOT_DATA_STRATEGY`）**：
  - 在 `planner-state.json`（不改 `chat.db` DDL）维护 `data_strategy`: `"local" | "upload" | "search" | "synth"`（独立常量 `SLOT_DATA_STRATEGY = "data_strategy"`，不混入 `SLOT_KEYS` 五项以免破坏旧 `task.analyze` 测试）。
  - 匹配显式无数据短语（如 `"没有数据"` / `"没数据"` / `"造数据"` / `"合成数据"` / `"搜公开数据集"` / `"找公开数据"` / `"上传数据"`）时写入 `data_strategy`（分别映射 `synth` / `search` / `upload`），不再追问本地路径，并发出 `upload_data` / `data_branch` 结构化卡片及 `#step-1` 子视图深链（`subview="data_lab"|"synth"|"public_hub"`）；在 `brief` 合成时用可读策略摘要占位（如 `"数据策略：合成蒸馏（synth，待在工作台生成）"`）。
  - `_run_staging_chain`（`planner.py:1556-1645`）当 `data_strategy in ("synth", "search")` 且无源文件/无有效 `data_path` 时，干净跳过 `importer.run_import`、`data.profile`、`audit.run` 与 `KIND_BUILD`（保留 `code.generate` 与后续 `selector.recommend` 骨架），回话并附带对应工作台 `data_branch` 深链卡片。
- **新手默认验收（`DEFAULT_NOVICE_ACCEPTANCE`）**：
  - 定义常量 `DEFAULT_NOVICE_ACCEPTANCE = "测试集基座对比指标优于基座 + 试聊对比人工体验通过"`。
  - 仅当用户已提供目标（或首轮有效微调意图）+（`data_path` 或 `data_strategy`）+（`base_model` 或 `"auto"`），且未给出技术指标（`loss`/`acc`/`exact-match`）也未命中 `_ACCEPTANCE_KEYWORD` 时，自动填入 `DEFAULT_NOVICE_ACCEPTANCE` 并附可修改提示。
  - 显式 `loss < 2.0` 等阈值表达式仍原样提取；`"验收：效果要好"` 等无阈值显式验收短语仍走降级标注（锁住 `tests/test_chat_backends.py:232-243` `test_req_m1_003_rule_acceptance_unparsed_degrades`）。
- **扩展模型识别（`_MODEL_TOKEN`）**：
  - 扩写 `planner.py:187-189` 正则为：
    `(?:[A-Za-z0-9.\-_]+/)?(?:qwen|deepseek|llama|mistral|gemma|glm|chatglm|yi|phi|baichuan|internlm|minicpm)[A-Za-z0-9.\-_]*\d[A-Za-z0-9.\-_]*`（大小写不敏感，保持 CJK 前后边界守卫与组织前缀捕获）。
  - 叠加 `core/selector.py:150` `DEFAULT_CANDIDATES`（及 `CATALOG_SERIES` `:124`）精确/大小写无关目录匹配。
  - 识别 `"auto"` / `"自动选型"` / `"帮我选模型"` 填入 `base_model = "auto"`（在 staging 选型步由 `selector.recommend` 落盘真实候选模型）。

### D4：`TOOL_REGISTRY` 选型、目标绑定与训后工具（严格分层）

- **分层硬约束**：`src/ftflow/agent/tools.py` **零 import** `ftflow.api`、`ftflow.supervisor`、`ftflow.deploy`、`ftflow.runtime`；`src/ftflow/core/chat.py` **零 import** `ftflow.deploy`；`src/ftflow/cli/` **零 import** `fastapi`；`scripts/fitness_check.sh` 退出码 `0`。
- **新增注入执行器键（`agent/tools.py:74-84`、`agent/planner.py:1324-1341`）**：
  - `EXEC_LIST_TARGETS = "list_targets"`（组合根在 `api/app.py:390` 与 `cli/main.py:2687` 无条件经 `setdefault` 注入 `executors_map`，即使调用方传入自定义 `executors` 也补齐，包装 `remote.list_remotes` 并在出口剥离 `"key"`、首项固定 `"local"`）。
  - `EXEC_PREFLIGHT_REMOTE = "preflight_remote"`（组合根同口径无条件经 `setdefault` 注入，包装 `orchestrate.preflight_deploy`；**仅返回 `list[runner.Check]` 预检清单，不是 `HardwareProfile`**）。
- **新增 5 个注册工具（`TOOL_REGISTRY`，全部 `extra="forbid"`、参数 `<= 5` / 函数 `<= 50` 行）**：
  1. `selector.recommend`（`tier="L2"`，保留只读 `apply=False` 默认值以匹配可逆写语义）：**仅在 `target == "local"` 时**调用 `core/hardware.py:404` `profile("local", root)`（内部复用缓存并在过期/缺失时调 `:202` `collect_local()`）与 `core/selector.py:891` `recommend()`。**远端目标**：由于 `orchestrate.preflight_deploy`（`deploy/orchestrate.py:322`）返回 `list[runner.Check]` 而非 `HardwareProfile`，当 `target != "local"` 时直接返回 `{"feasible": None, "applied": False, "choices": [], "warnings": [...], "warning": "远端目标暂未注入硬件画像执行器，已跳过自动改写 project.yaml"}`，不报错、不改写 `project.yaml`。**CPU-only 安全**：本机 `Recommendation.choices == []` 时返回 `choices=[]` + `warnings` + `applied=False`，不抛 500、不改写 `project.yaml`。当用户已显式指定 `model_id`（且非 `"auto"`），默认保留该模型不覆盖，仅当 `allow_model_override=True` 才替换 `model.id`。**L2 可逆写（`apply=True`）**：强制经 `spec.validate_mapping`（复用/对齐 `generator.apply_recommendation` `core/generator.py:772` 的 Spec 校验写入）、`paths.assert_no_symlink_chain`、临时文件 + `os.replace` 原子落盘，并调用 `lifecycle.append_project_audit(root, project, {...})`（`core/lifecycle.py:153`）写入审计记录。
  2. `target.list`（`tier="L1"`）：通过 `EXEC_LIST_TARGETS` 读取目标机清单，输出 `list[dict[str, Any]]`，首项固定为 `{"alias": "local", "label": "本机", "kind": "local", ...}`，其余远端项显式 `pop("key", None)` 剥离 SSH 私钥路径（与 `GET /api/conversations/{cid}` 的 `targets` 形状完全一致）。
  3. `eval.run`（`tier="L3"`, `approval_kind="deploy"`, 卡片 `payload.action == "eval"`）：走完整幂等生命周期（`jobs.idempotency_lookup` / `claim` / `bind` / `release`，对齐 `tools.py:793/885/991/1237/1379`）；先执行 R2 硬门禁 `audit.audit_overlaps(project_dir, require_splits=True)`，失败时透传 `int(result.get("exit_code") or EXIT_LEAK)`；通过后调用 `runner.describe_eval` 与 `EXEC_START_DETACHED` 起后台评测 Job（绝不覆写 `conversations.job_id`）。
  4. `model.export`（`tier="L3"`, `approval_kind="deploy"`, 卡片 `payload.action == "export"`）：`ModelExportParams.dry_run` 类型为 `StrictBool = False`；`_require_approval(registry_spec, approval, params=None)`（`tools.py:417, 486`）**仅**在 `registry_spec.name == TOOL_MODEL_EXPORT` 且 `params.dry_run is True` 时允许免卡调用 `model_export.describe_model_export` 预览；`dry_run=False` 强制要求已批准 `kind="deploy"` 且 `payload.action == "export"` 卡片。严禁调用 `llama_cpp.install_llama_cpp`（`core/llama_cpp.py:551`），绝不自动下载 `llama.cpp`；真实执行走 `EXEC_START_DETACHED`（绝不覆写 `conversations.job_id`）。
  5. `playground.status`（`tier="L1"`）：只读查询工程可用 adapter 列表与试聊就绪状态（基于 runner.list_adapters，不启停进程）。
- **修复 `_code_generate` 硬编码 `qlora`/`local`**：
  - `src/ftflow/core/workspace.py:180-210` 的 `NewProjectOptions` 增补 `target: str | None = None`（共计 5 字段），`_apply_spec_options` 在 `opts.target` 非空时写入 `spec["training"]["target"]`（对齐 `core/spec.py:225`）。
  - 注意：`workspace.py:194` 的 `auto_method=True` 仅在 `platform.system() == "Darwin"` 时把缺省方法收敛为 `"lora"`；Linux CPU VM 在 `selector.recommend` 返回 `choices == []` 时保留模板默认值，不做无证据改写。
  - `src/ftflow/agent/tools.py:808-824` 的 `_code_generate` 从 `params.spec` 提取可选 `training.steps[0].method` 与 `training.target`，以 `auto_method=(method is None)` 传入 `NewProjectOptions`；`planner.py:2278` 的 `draft_spec_mapping` 不再硬编码 `"qlora"`（缺省留空交由 `NewProjectOptions(auto_method=True)` 或选型步填写）。
- **staging 链接入选型器（`planner.py:1556-1645`）**：
  - 在 `data.profile` 之后（若为 `synth`/`search` 无数据骨架分支，则在 `code.generate` 之后）调用 `selector.recommend(project=name, target=target, apply=True, allow_model_override=(model_slot == "auto"))`（仅 `target == "local"` 时真采硬件并原子改写，远端安全跳过改写并附告警）并落成对 `tool_call`/`tool_result` 消息与 `selector_summary` 卡片。
- **部署卡片目标机读取与审批前覆写（`core/chat.py:1085-1155, 1317-1348` + `api/routes_chat.py:308-363`）**：
  - `core/chat.py` 增加**单槽位**可选钩子 `_REMOTE_DEPLOY_PREFLIGHT: RemoteDeployPreflight | None = None` 与 `register_remote_deploy_preflight(fn)`（对齐 `hardware.register_remote_runner` `:248-254`，多次 `create_app()` 幂等覆写而非追加列表，保证 `core/` 零 `deploy` import）；组合根在 `api/app.py` 与 `cli/main.py` 注入 `orchestrate.preflight_deploy` 封装。
  - `_create_deploy_card(root, cid, project)` 在 `core/chat.py` 显式 `import yaml`，安全防护 `project.yaml` 缺失/损坏/非 dict 或 `training.target` 非法（一律缺省回退 `"local"`），设 `scope_key = f"deploy:{project}:{target}"`；非 `"local"` 且钩子已注册时调用远端预检，并捕获 `FtwError` 落为失败预检条目（`ok=False`）而不中断 `on_job_terminal`。
  - **单事务原子更新 `payload_updates`（消除 TOCTOU 竞态）**：直接在 `chat.decide_approval(..., *, note: str | None = None, decided_by: str = "human", payload_updates: Mapping[str, Any] | None = None)`（`core/chat.py:1085`）增加可选关键字参数 `payload_updates`，在同一 `BEGIN IMMEDIATE` 事务内校验 `status == 'pending'`、合并 `payload_updates`（保留 `decision_note`）并执行唯一条件 `UPDATE approvals SET status = ?, decided_at = ?, decided_by = ?, payload_json = ? WHERE id = ? AND status = 'pending'`（不再拆分独立的 `update_pending_approval_payload` 事务）。
  - `ApprovalDecisionRequest`（`routes_chat.py:62-66`）新增可选 `target: str | None = Field(default=None, max_length=64)`；`decide_conversation_approval`（`:308-363`）三处必改：
    1. `jobs.request_fingerprint({"decision": payload.decision, "note": payload.note, "target": payload.target})`（纳入 `"target"`）；
    2. 当批准 pending 起训卡且传 `target` 时，**先**校验 `target == "local"` 或存在于已登记远端列表（非法释放幂等锁并返 `422`）并跑本机/远端预检（`FtwError` 如退出码 `13`/`18` 或任意 `check.ok is False` 均释放幂等锁并返回对应 Problem 响应，**不落 `approved`**），通过后才调用 `decided = chat.decide_approval(..., payload_updates={"target": target, "scope_key": f"deploy:{project}:{target}", "preflight": checks})`；
    3. 把新返回的 **`decided`**（而非 `:314` 读出的旧 `record`）传入 `planner.run_decision_consequences(root, cid, decided, ...)`。

### D5：`LlmChatBackend` 死循环修复、全意图与全动作路由

- **优先判改码意图与扩展提示词**：`LlmChatBackend.turn`（`planner.py:943-962`）在调用 `self._complete(prompt)` 之前先执行 `_edit_intent_turn(user_input)`（与 `RuleChatBackend.turn` `:732-734` 同序）；同时把 `INTENT_EDIT` 加入 `LLM_INTENTS`（`planner.py:131-137`）并在 `LLM_SYSTEM_PROMPT`（`:253`）的 intent schema 中补入 `edit_code`（`"provide_info|confirm|revise|action|edit_code|off_topic"`），避免 LLM 返回 `edit_code` 时误触发降级。
- **完整覆盖 `_resolve_llm` 在 `not gaps` 时的全部意图（`planner.py:987-1015`）**：
  1. `state == BRIEFING` + `intent == INTENT_CONFIRM` + `not changed`：返回 `Turn(..., actions=(ACTION_CONFIRM_BRIEF,))`，**严禁携带 `BRIEF_KEY`**，使 `handle_user_message:2349-2353` 准确命中 `is_brief_confirm = True` 并触发 `_confirm_brief`；
  2. `state == BRIEFING` + `intent == INTENT_REVISE` + `not changed`：`next_state = _propose_state(state, ChatState.CLARIFYING)`（由 `handle_user_message:2361-2362` 调 `_reject_pending_brief` `:2150` 撤销待批简报卡），**不重发 `BRIEF_KEY`**；
  3. `state == BRIEFING` + `intent == INTENT_OFF_TOPIC`：**不发 `BRIEF_KEY`**，保留连续 2 轮 `ACTION_ESCALATE`（`OFF_TOPIC_ESCALATE_AFTER = 2`，`:161, 679`）；
  4. `intent == INTENT_ACTION`：执行 `_detect_actions(user_input)`（并叠加经白名单校验的结构化 LLM `actions`，若提供），保证全部动作路由在 `LlmChatBackend` 下同样生效；
  5. `intent == INTENT_EDIT`：调用 `_edit_intent_turn(user_input)`；
  6. **严格发射守卫**：仅当 `state in (ChatState.DRAFTING, ChatState.CLARIFYING, ChatState.BRIEFING)` 且 `not gaps` 且 `(changed or state != ChatState.BRIEFING)` 时才允许产出 `BRIEF_KEY`（严禁在 `STAGING`/`RUNNING`/`DONE`/`APPROVED`/`FAILED`/`CANCELLED` 发射）。
- **发射端守卫覆盖 `RuleChatBackend.turn` 与 `_resolve_complete`（`planner.py:599-617, 746-751`）**：
  - 在 `DONE` 态（以及 `STAGING`/`RUNNING`/`APPROVED`/`FAILED`/`CANCELLED`），槽位类输入**不得**命中 `_resolve_complete` 或输出失实的 `"简报已就绪，请确认。"`；改为提示用户执行显式重开（`ACTION_REOPEN` / 「开始新回合」）或调用训后动作（`_edit_intent_turn` 与动作关键词仍正常放行）。
  - 消费端（`handle_user_message:2370-2371`）同步限定仅 `current in (DRAFTING, CLARIFYING, BRIEFING)` 才允许执行 `_enter_briefing`。
- **补齐全部缺失动作路由与 `_ACTION_WORDS` 优先级（Rule 与 LLM 共用）**：
  - 扩展动作常量与 `_ACTION_WORDS`（`planner.py:140-146, 225-237`）：`ACTION_TARGETS = "targets"`、`ACTION_EVAL = "eval"`、`ACTION_EXPORT = "export"`、`ACTION_PLAYGROUND = "playground"`、`ACTION_REOPEN = "reopen"`。
  - **特异性抑制规则**：`_detect_actions`（`:533`）中具体动作（`ACTION_EVAL`、`ACTION_EXPORT`、`ACTION_PLAYGROUND`、`ACTION_REOPEN`、`ACTION_TARGETS`、`ACTION_LOGS`、`ACTION_DIAGNOSE`、`ACTION_STATUS`、`ACTION_STOP`）任一命中时，抑制泛词 `("开始", ACTION_DEPLOY)`（确保 `"开始评测"` / `"开始导出"` / `"开始试聊"` 不会误触发 `ACTION_DEPLOY`）。
  - 在 `handle_user_message`（`planner.py:2336-2361`）补齐确定性处理器：
    - `ACTION_LOGS` -> 调用 `TOOL_JOB_LOGS`（摘要 + `logs_excerpt` 卡片 + `subview="logs"` 深链）；
    - `ACTION_DIAGNOSE` -> 调用 `TOOL_TRAIN_DIAGNOSE`（带证据 `diagnose_summary` 卡片）；
    - `ACTION_TARGETS` -> 调用 `TOOL_TARGET_LIST`（剥离 `"key"` 且首项 `"local"` 的 `target_picker` 卡片）；
    - `ACTION_EVAL` -> 生成 `kind=deploy` + `payload.action="eval"` 审批卡（L3，批准后起评测 Job，不改 `conversations.job_id`）；
    - `ACTION_EXPORT` -> 默认先调 `model.export(dry_run=True)` 预览并出 `kind=deploy` + `payload.action="export"` 审批卡（L3，不装 `llama.cpp`、不改 `conversations.job_id`）；
    - `ACTION_PLAYGROUND` -> 调用 `TOOL_PLAYGROUND_STATUS` 并附 `playground_status` 卡片与 `view="playground"` 深链；
    - `ACTION_REOPEN` -> **显式守卫 `current == ChatState.DONE`**（否则抛 `FtwError(..., code=EXIT_INVALID_STATE)` / 退出码 `31`），调用 `chat.transition(root, cid, "clarifying")`（边 #14），清空 `planner-state.json` 中本轮迭代键（`slots`、`data_strategy`、`approval_id`、`deploy_failed`），同时保留历史消息与审计（`conversations.job_id`/`project` 经 `COALESCE` 保持原值，直到新一轮 staging 调用 `set_job` 覆盖）。
- **修复 `_approved_card` 严格匹配（`planner.py:1689-1701`）**：
  - 将原 `(payload_action == ACTION_STOP) == (action == ACTION_STOP)` 替换为严格匹配：`action is None` 仅匹配 `payload_action in (None, "", "train")`；否则精确要求 `payload_action == action`（如 `"stop"`, `"eval"`, `"export"`），防止 `eval`/`export` 卡被 `_run_deploy` 误当作起训卡。同步更新 `tools.py:417-449, 486` 的 `_require_approval(registry_spec, approval, params=None)` 拒绝非起训 action 误调 `train.deploy`（并拦截 `eval.run`/`model.export` 与其他 `action` 混用）。

### D6：建工程前上传、嵌入卡片与延迟深链（`REQ-ECO-005`）

- **建工程前上传端点 `POST /api/conversations/{cid}/uploads`（`routes_chat.py`，`async def` 流式处理）**：
  - **路径与参数校验**：落盘前先用 `CID_PATTERN`（`r"^conv-\d{8}-\d{6}-[0-9a-f]{4}$"`，与 `agent/tools.py:87` 同式，避免 `core/` 反向依赖 `agent/`）校验 `cid`；对原始文件名与 `unquote()` 解码后文件名**双重**拒绝 `..`、`/`、`\` 及控制字符（`ord(ch) < 0x20 or ord(ch) == 0x7f`，对齐并严于 `routes_data.py:271-274`）；扩展名白名单 `{".jsonl", ".json", ".csv", ".xlsx"}`。
  - **流式体积上限与 HTTP 413**：复用 `routes_data.py:71-72` `MAX_UPLOAD_BYTES = 100 * 1024 * 1024`（支持 `FTFLOW_MAX_UPLOAD_BYTES`），按 64 KiB 分块流式写入并超限立即中止，**直接返回 `problem_response(request, 413, ...)`**（禁止抛 `FtwError(code=EXIT_SOURCE)`，因 `api/common.py:119` 将 `EXIT_SOURCE` 映射为 HTTP `502`！）。
  - **幂等免重放、TTL 清理与全路径失败清理**：本端点每次生成唯一 `<upload_id>`（`upl-<hex12>`）暂存目录，显式豁免 `Idempotency-Key` 去重；受理前按 `UPLOAD_TTL_SECONDS = 24 * 3600`（对齐 `routes_data.py:73, 247` `_cleanup_stale_uploads`）清理过期暂存；在 `413`、`preview_upload` 抛 `FtwError` 或任意 `BaseException` 时一律执行 `shutil.rmtree(upload_dir, ignore_errors=True)` 清理 `<upload_id>` 目录。
  - **异步卸载与符号链接防护**：落盘路径 `agent/chat/<cid>/uploads/<upload_id>/source<ext>`，读写前均调 `paths.assert_no_symlink_chain`（`core/paths.py:27`）；会话为 `cancelled` 时返回 HTTP `409`（`EXIT_INVALID_STATE = 31`）；经 `await asyncio.to_thread(importer.preview_upload, dest_path)`（`core/importer.py:1510`）避免阻塞事件循环，返回预览列名、行数估计、推荐映射与 `staging_path`（相对工作区路径）。
- **前端模块拆分、运行时解析与静态卫生红线**：
  - 新建零 `import`、Node 22 原生可擦除 TS 语法的 `web/src/lib/m2c_helpers.ts`（深链校验对齐严格正则/白名单、上传文件格式/体积校验、卡片/动作安全解析、目标选项格式化、`shouldReopenStream`）。
  - 扩展 `web/src/lib/api.ts`：补齐类型 `ChatTextContent.cards?`/`links?`、`ChatTrainReportContent.links?`、`ConversationDetail.approval_details?`/`targets?`/`last_event_seq?`，**同步更新运行时解析器 `parseTextContent`（`:2408`）、`parseTrainReportContent`（`:2510`）、`getConversation`（`:2587`）**并新增 `parseDeepLink`、`parseChatCard`、`parseApprovalDetail`、`parseChatTarget` 助手；`decideApproval`（`:2657`）保持既有 6 参并注记历史豁免（`AGENTS.md §4 #2`），追加可选尾对象参数 `options?: { target?: string | null }`（不新增第 7 个位置参数）；导出 `uploadConversationData`。
  - 扩展 `web/src/lib/chat.ts`：`openConversationEvents`（`:141, 183-193`）新增 `initialCursor?: number`（默认 `0`）与 `currentState?: string | null` 非终态回放守卫；保持 `new EventSource` 全站唯一 1 处（`:287`，符合 `check_m1d_monitoring.mjs:412-418`）。
  - 新建 `web/src/components/ChatDataUploadCard.tsx` 与 `web/src/components/ChatActionCards.tsx`；在 `ChatView.tsx` 的 `openConversation`、恢复 `useEffect`、`reload`、`handleCreate`、`leaveConversation` 5 处完整同步/清空 `approvalDetails`、`targets`、`lastEventSeq`（并保留 `check_m1a_fixes.mjs:195-220` 全部断言）。
  - **严格按钮化与零裸色值**：所有深链与卡片动作一律使用 `<button type="button">`，全站零外链 `<a href>`（`check_m1e_eval_export.mjs:411-419`、`check_m2b_hub.mjs:139`）；`.tsx` 原文（含注释）零 `#hex` / `rgb()` / `hsl()`（`check_m1e_eval_export.mjs:405-406`），`styles.css` 仅在末尾追加使用 CSS 主题令牌的新样式类（`chat-m2c-*`）。
- **`App.tsx` 延迟深链（`pendingDeepLink`）、缺失工程退出与全部 `view`/`step`/`subview` 行为**：
  - 在 `App.tsx` 新增 `pendingDeepLink` 状态与专用 `useEffect`，**位置严格排在 `useEffect([selected])`（`App.tsx:460-474`）与 `useEffect([view])`（`App.tsx:486-488`）之后**。
  - 当深链指向的 `project` 不在当前列表时先调 `fetchProjects(token)` 刷新一次；**若刷新完成后目标工程仍不存在，立即清空 `pendingDeepLink` 并展示错误/提示文案**（避免悬空死循环）。
  - 完整枚举 `view` / `step` / `subview` 路由行为：`view`（`"home" | "workspace" | "playground" | "chat" | "doctor"`）切换主视图；`subview` 为 `"synth"`/`"public_hub"` 时切 `uiMode="simple"` 并展开 `synthWizardOpen`（`"synth"`）或滚动至对应面板（`"public_hub"`）；`"data_lab"` 滚至 `#step-1`；`"model_config"`/`"recommend"` 滚至 `#step-2`（`"recommend"` 并设 `recommendDetailsOpen=true`）；`"eval"`/`"export"`/`"code"` 分别滚至 `#step-4`/`#step-5`/代码区（`ProjectCodePage`）；`"logs"`/`"series"` 在 `[selected]`/`[view]` 清理完成后的下一个提交周期按 `job_id` 设 `logTarget`/`seriesTarget` 并滚至 `#job-monitor-section`；仅指定 `step`（`"step-1".."step-5"`）时直接滚至对应锚点。
  - 逐字保留全部 10 项既有 `web/scripts/check_*.mjs` 的锚点、顺序与自闭合 JSX 计数（`App.tsx` `#step-1` `<DataLabPanel` `:1848` < `<SynthDataWizard` `:1872` < `<PublicDatasetPanel` `:1900` < `id="step-2"` `:1911` < `<ModelConfigPanel` `:1913` < `id="step-3"` `:1942`，开发者分支 `<ModelConfigPanel` `:2079` < `<ProjectCodePage` `:2099`；`ChatView` `:2256`；`ExportDeployPanel`=1、`DevExportCard`=2、`PlaygroundPanel`=3、`DataReports`=3、`SynthDataWizard`=1、`PublicDatasetPanel`=1；`ChatView.tsx` 保留 `check_m1a_fixes.mjs:195-220` 断言）。
- 新建第 11 项自检脚本 `web/scripts/check_m2c_chat.mjs`。

## 被否方案

- **在 `chat.db` 新增 `conversation_cards` 表或改 `messages.type` `CHECK` 约束**：违反 Zero-DDL 兼容性并迫使老库重建迁移；改为在 `TextContent`/`TrainReportContent` 增补可选 `cards`/`links` 并通过 `@model_serializer` 省略 `None` 字段。
- **在 `DONE` 态发起 `eval`/`export` 时调用 `chat.set_job` 复用 `conversations.job_id`**：会导致 `on_job_terminal` 误把评测/导出终态当作训练主 Job 终态回填；改为 `conversations.job_id` 仅保留训练主 Job，后置任务 ID 落入消息/卡片与 `planner-state.json`。
- **拆分 `update_pending_approval_payload` 与 `decide_approval` 两笔事务**：并发批准同一张卡片时存在 TOCTOU 竞态；改为向 `chat.decide_approval` 增加 `payload_updates`，在单笔 `BEGIN IMMEDIATE` 事务内原子合并与置状态。
- **用 `orchestrate.preflight_deploy` 给 `selector.recommend` 提供远端硬件画像**：类型不匹配（返回 `list[runner.Check]` 而非 `HardwareProfile`）；改为仅 `target == "local"` 调用 `hardware.profile("local", root)` 并允许 L2 自动写回，远端安全跳过并返回显式告警。
- **把 `DONE` 从 `STREAM_TERMINAL_STATES` 中移除**：会破坏 `tests/test_api_chat_sse.py:127-154` 的终态自然收流契约；改为保留 `STREAM_TERMINAL_STATES`，只把 `DONE` 移出 `MESSAGE_CLOSED_STATES` 并双端修复 SSE 回放（后端按当前状态判 `terminal`，前端传 `initialCursor: detail.last_event_seq` 与 `currentState` 守卫）。
- **上传超限抛 `FtwError(code=EXIT_SOURCE)`**：`api/common.py:119` 将 `EXIT_SOURCE` 映射为 HTTP `502` 而非 `413`；改为直接返回 `problem_response(request, 413, ...)`。
- **在 `agent/tools.py` 直接 import `deploy.remote` / `deploy.orchestrate` 或在 `core/chat.py` 直接 import `deploy`**：违背 `AGENTS.md §3.1` 与 `scripts/fitness_check.sh`；改为 `executors_map` `setdefault` 注入与单槽位 `register_remote_deploy_preflight` 回调注册。
- **用 `<a href="#...">` 或外链渲染深链卡片**：违反 `check_m1e_eval_export.mjs:411-419` 与 `check_m2b_hub.mjs:139`；改为 `<button type="button">` 回调 `App.tsx` 的 `pendingDeepLink`。
- **在 `model.export` 工具内自动调用 `llama_cpp.install_llama_cpp`**：违背 R4 与离线安全约束（`AGENTS.md §1.3` 已注明内置 SHA-256 为空，fail-closed 退 `10`）；仅提供 `dry_run` 预览与 L3 审批执行。

## 后果、风险与回滚

- **正面后果**：端到端打通 `REQ-ECO-004` 与 `REQ-ECO-005`（无数据分流、新手默认验收、宽模型识别、选型器接入 staging 消除硬编码 `qlora`/`local`、远端目标预检与单事务审批覆写、LLM 确认死循环与幽灵简报卡清零、全动作路由与特异性抑制、`DONE` 后原位评测/试聊/导出与边 #14 新迭代、建工程前流式上传、嵌入卡片、运行时解析与延迟深链），同时维持 `chat.db` Zero-DDL 与 `uv.lock` 35 包冻结。
- **风险与安全边界**：
  1. **路径穿越、符号链接链与上传清理**：`cid` 必过 `CID_PATTERN`；原始与 `unquote()` 文件名均拦截 `..`/`/`/`\`/控制字符；`DeepLink.report_ref` 走严格相对路径正则白名单，`job_id` 走 `^[A-Za-z0-9._-]{1,64}$`；读写前执行 `paths.assert_no_symlink_chain`；超限直接返回 HTTP `413`，任意失败清理 `<upload_id>` 目录并设 TTL 过期清理。
  2. **SSH 私钥路径泄露**：`target.list` 工具与 `GET /api/conversations/{cid}` 的 `targets` 共享同一形状（首项 `"local"`），均显式 `pop("key", None)` 剥离私钥路径，对齐 `routes_targets.py:59-63`。
  3. **审批竞态、重放指纹与旧对象风险**：`chat.decide_approval(..., payload_updates=...)` 在单笔 `BEGIN IMMEDIATE` 事务内原子合并与置状态，已决/过期卡返码 `32`/HTTP `409`；`request_fingerprint` 包含 `target`；预检失败（含 `13`/`18`）释放幂等锁且不落 `approved`；`run_decision_consequences` 接收新返回的 `decided`。
  4. **CPU-only / 远端安全与 L2 审计**：`selector.recommend` 仅本机调 `hardware.profile("local", root)`（远端跳过改写并告警），`choices == []` 不崩溃且 Linux 不强行改 `"lora"`，本机 `apply=True` 必过 Spec 校验、原子写与 `lifecycle.append_project_audit`；单测全程离线。
  5. **`conversations.job_id` 覆写防护**：`eval`/`export` 仅通过卡片与 `planner-state.json` 跟踪 `job_id`，严禁覆盖训练主 Job。
  6. **前端静态锁与 SSE 回放安全**：`web/src/lib/chat.ts:287` 唯一 `new EventSource` 并支持 `initialCursor`/`currentState` 防历史终态回放；全站 `.tsx` 零外链 `<a href>`、零 `#hex`/`rgb`/`hsl`（含注释）、零 `any`；`m2c_helpers.ts` 零 `import`；`check_m1a_fixes.mjs:195-220` 全留。
  7. **`chat.db` 向后兼容**：DDL 零改动，省略 `None` 保证老消息与 `test_chat_contract.py:174` / `test_chat_store.py:96,217` / `test_api_chat.py:380` / `test_api_chat_sse.py:106` 逐字一致。
  8. **`AGENTS.md` 字节预算**：当前 `AGENTS.md` 为 `388 行 / 32,559 字节`，距 32 KiB（32,768 字节）仅余 **209 字节**余量，本里程碑全部任务严禁改动 `AGENTS.md`。
- **回滚**：按 Tasks 1–6 独立提交，任一任务可单独 `git revert`；无破坏性 SQLite DDL 或 Canonical Spec 变更；若回滚 Task 1 需同步回退 `test_chat_contract.py` / `test_chat_store.py` 对应测试对账。

## 验收判据（GWT）

1. **`REQ-ECO-004`（Zero-DDL、严格模型边界与 `DONE` 解锁）**：Given `chat.db` 含已 `done` 会话及既有 `running -> done` 审计行，When 在 `done` 态发送评测/试聊/导出/日志/诊断或显式重开消息，Then `TextContent(text="x").model_dump(mode="json") == {"text": "x"}`、`DeepLink`/`CardAction`/`ChatCard` 满足正则/载荷/列表上限与跨字段校验、`ensure_message_open`（含已更新 docstring）放行 `done`/`failed` 并拒绝 `cancelled`（码 `31`）、边 #14 `done -> clarifying` 合法且保留历史审计、`done -> running` 与 `cancelled -> clarifying` 仍抛码 `31`、`chat.latest_event_seq` 返回当前最大事件 `seq`、服务端 SSE 按当前 `conversation.state` 判 `terminal` 且前端传 `initialCursor: detail.last_event_seq` + `currentState` 不重放历史终态、`eval`/`export` 不覆写 `conversations.job_id`。
2. **`REQ-ECO-004`（无数据分流、默认验收与宽模型识别）**：Given 首轮不含 `data_path`，When 输入 `"帮我微调一个自己的模型"` 或 `"跳过"`，Then `test_req_m1_003_rule_backend_clarify_no_key`、`test_req_m1_003_rule_skip_rejected_on_required_slot` 与 `test_req_m1_005_task_analyze_gaps_and_evidence` 保持原样通过；When 输入显式 `"没有数据，想造数据"` / `"搜公开数据集"` / `"上传数据"` 或 `DeepSeek-R1-Distill-Qwen-1.5B` / `auto`，Then 写入 `planner-state.json` `data_strategy` 并发出卡片+深链，staging 在 `synth`/`search` 无文件时跳过 `run_import`，无指标且槽位齐时自动填入 `DEFAULT_NOVICE_ACCEPTANCE`（显式 `loss < 2.0` 与 `unparsed_degrades` 不受影响）。
3. **`REQ-ECO-004`（工具分层、本机选型、单事务审批覆写与 L3 卡片）**：Given `agent/tools.py` 零 `api`/`supervisor`/`deploy`/`runtime` import、`core/chat.py` 零 `deploy` import、`cli/` 零 `fastapi` import，When 走 `staging` 链与远端起训审批，Then `executors_map` 经 `setdefault` 无条件补齐且 `register_remote_deploy_preflight` 为单槽位幂等注册；`code.generate` 透传 `method`（缺省 `auto_method=True`，仅 Darwin 回退 `"lora"`）与 `target`；`selector.recommend` 仅 `target=="local"` 调 `hardware.profile("local", root)`（远端跳过改写返回告警），CPU-only（`choices == []`）安全不崩且默认不覆写显式 `model_id`，本机 `apply=True` 经 Spec 校验 + `assert_no_symlink_chain` + 原子写 + `lifecycle.append_project_audit`；`target.list` 与详情 `targets` 同形（首项 `"local"`）并剥离 SSH `"key"`；`_create_deploy_card` 安全读取 `project.yaml` `training.target`（预检 `FtwError` 转为失败检查项）；审批覆写 `target` 时指纹含 `target`、预检失败（如 13/18）释放锁不批准、成功时单事务 `decide_approval(..., payload_updates=...)` 并把 `decided` 传入 `run_decision_consequences`；`eval.run` 走幂等链 + R2 `audit_overlaps(require_splits=True)` 并透传退出码；`model.export` 仅 `StrictBool` `dry_run is True` 可免卡预览且不自动安装 `llama.cpp`。
4. **`REQ-ECO-004`（LLM 全意图/死循环清零、Rule 发射守卫与动作优先级）**：Given LLM/Rule 后端，When 在 `BRIEFING` 态收到 `INTENT_CONFIRM` / `INTENT_REVISE` / `INTENT_OFF_TOPIC` / `INTENT_ACTION` / `INTENT_EDIT` 或在 `DONE` 态收到槽位类文本与 `"开始评测"`/`"开始导出"`，Then `LLM_SYSTEM_PROMPT` 与 `LLM_INTENTS` 均含 `edit_code`、`BRIEFING` 纯确认无 `BRIEF_KEY` 触发 `_confirm_brief`、`revise` 退回 `CLARIFYING` 撤卡、`off_topic` 保留 2 轮转人工、`INTENT_ACTION` 走 `_detect_actions` + 白名单、`INTENT_EDIT` 走 `_edit_intent_turn`；Rule 与 LLM 在 `STAGING`/`RUNNING`/`DONE` 态均不 emit `BRIEF_KEY` 或失实 `"简报已就绪"`；具体动作抑制 `"开始"` 泛词；`ACTION_REOPEN` 仅限 `DONE`（否则码 `31`）并清理 `slots`/`data_strategy`/`approval_id`/`deploy_failed`；`_approved_card` 严格区分 `train`/`stop`/`eval`/`export`。
5. **`REQ-ECO-005`（建工程前流式上传、规范 Schema、前端解析、延迟深链与全量门禁）**：Given 未建工程与已生成工程会话，When 上传合法 `.jsonl/.json/.csv/.xlsx`（`<= 100 MiB`）或点击卡片深链按钮，Then `cid` 必过 `CID_PATTERN`、原始与 `unquote` 非法名/穿越/`cancelled`（409）/超限（HTTP `413`）被拦截且全路径清理 `<upload_id>` 目录、豁免幂等键并做 TTL 清理、合法文件经 `assert_no_symlink_chain` 与 `asyncio.to_thread(importer.preview_upload, ...)` 落盘；`GET /api/conversations/{cid}` 返回规范 `approval_details`（映射）、`targets`（`"local"` 居首）、`last_event_seq`；`api.ts` 更新 `parseTextContent`/`parseTrainReportContent`/`getConversation`、`decideApproval` 用尾对象参数；`ChatView` 在 5 处生命周期同步/清空新状态且保 `check_m1a_fixes.mjs:195-220`；`App.tsx` 深链 effect 排在 `[selected]`/`[view]` 之后、缺失工程刷新后仍不存在则清状态报提示、覆盖全部 `view`/`step`/`subview`；`pnpm -C web build`、全部 **11 项** `web/scripts/check_*.mjs`、`uv run ruff check .`、`uv run mypy`、`bash scripts/fitness_check.sh` 与 `uv run pytest`（除已知 VM 基线外）全部通过。
