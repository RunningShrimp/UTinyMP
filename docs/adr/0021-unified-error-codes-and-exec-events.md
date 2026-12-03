REQ: REQ-OPS-001, REQ-M1-009

# ADR-0021 统一错误码与 HTTP 映射、执行域事件载荷与审批扩展评估

- 状态：已接受（2026-12-03）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/errors.py`、`src/ftflow/api/app.py`（全局错误映射与 `_problem_body`）、`src/ftflow/supervisor/monitor/{__init__,evaluator,rules}.py`、`src/ftflow/supervisor/worker.py`、`src/ftflow/core/chat.py`（本期 `defer_stop_ddl` 不动冻结 DDL，见 §3）、`docs/design/architecture.md §9.4`、`docs/design/agent-workflow/09-contracts.md §6/§7`
- 相关：ADR-0014（chat.db）、ADR-0019（`state/signals/` 事件流）、`docs/design/architecture.md §9.4`、`docs/design/agent-workflow/09-contracts.md §6/§7`、AGENTS §2.6 R1/R2/R4/R6、§3.4 #4

## 背景

代码与设计文档核对后发现三处契约漂移，若不收口将导致前端、CLI 与文档各说各话：

1. **三套错误码 → HTTP 状态码映射口径冲突**：
   - `docs/design/architecture.md §9.4`、`docs/design/agent-workflow/09-contracts.md §7` 与 `src/ftflow/api/app.py` 现行三处分散映射（`SESSION_PROBLEM_TYPES`、`DATA_PROBLEM_MAP`、`_target_failure` 与全局 `ftw_error_handler`）在 6 个退出码上不一致：
     - 码 5（质量门未过）：`architecture.md` 写 409，`09-contracts.md` 写 422，`api/app.py` 未映射（回落 500）。
     - 码 6（需审批 R4）：`architecture.md` 写 `403 + approval_id`，`09-contracts.md` 与 `DATA_PROBLEM_MAP` 写 `409 + urn:ftflow:error:approval-required`，全局 `ftw_error_handler` 未映射。
     - 码 10（预检失败）：`architecture.md` 写 412，`09-contracts.md` 与 `deploy_project` 写 `422 + checks[]`，`_target_failure` 写 507。
     - 码 13（远端不可达）：`architecture.md` 写 504，`09-contracts.md` 与 `_target_failure` 写 502。
     - 码 14（预算超限）：`architecture.md` 写 402，`09-contracts.md` 写 422，`api/app.py` 未映射。
     - 码 12/15/16/17 尚未进全局映射表，依赖各路由手工捕获，遗漏即静默退化为 500。
   - 此外，`architecture.md §9.4` 承诺 Problem Details 带扩展字段 `code`（CLI 退出码），而 `api/app.py` 的 `_problem_body` 当前仅输出 `type/title/status/detail/instance`（加按需 `hint`），不含 `code`。
2. **执行域 9 个事件载荷与接入现状未对齐**：
   - ADR-0019 文档写嵌套信封 `{"seq", "event", "at", "data": {...}}`，而 `supervisor/monitor/__init__.py` 的 `append_signal` 实际落盘为扁平顶层 `{"seq", "event", "at", "job_id", ...}`；部分字段名与 `09-contracts.md §6` 不一致（如 `train.milestone.epoch_done` 实写 `{epoch, epoch_float}` 缺 `project/total_epochs`；`train.alert.metric` 的 `evidence` 在 `rules.py` 为 `dict` 而契约写 `[{path, line, text}]`）。
   - `train.heal.applied`、`train.heal.approval_required`、`train.retry.scheduled` 三个事件常量已定义，但 `supervisor/worker.py` 目前只写 `recovery.json` 与 `job_events`，尚未向 `state/signals/{job_id}.jsonl` 发射。
3. **`chat.db` `approvals.kind` 缺少 `'stop'` 的边界争议**：
   - `core/chat.py` 的 `APPROVALS_SCHEMA` 将 `kind` 约束为 `('brief','collect','split','deploy','code','heal')` 六类，不含 `'stop'`。对话中用户表达「先停掉/不用跑了」时，LLM 可能误判触发 `train.stop` 破坏在跑训练（R1），但若强行改表结构又涉及 SQLite `CHECK` 约束迁移与紧急止损延迟权衡。

## 决策

### 1. 全局错误码与 HTTP 映射唯一事实源（收口 `architecture.md §9.4`、`09-contracts.md §7` 与 `api/app.py`）

- 在 `src/ftflow/core/errors.py` 补全全部退出码具名常量（`EXIT_*`），在 `src/ftflow/api/app.py` 建立**单一全局表** `EXIT_CODE_PROBLEM_MAP`，取代分散的 `SESSION_PROBLEM_TYPES` / `DATA_PROBLEM_MAP` 局部重复定义；`architecture.md §9.4` 与 `09-contracts.md §7` 同步更新为下表，不再维持两套口径（AGENTS §0.2 #1）。
- **Problem Details `code` 扩展字段裁决**：
  - `_problem_body` 增加可选参数 `code: int | None = None`；由 `FtwError` 转换出的 Problem Details 响应**一律**附带整数扩展字段 `"code": exc.code`（与 CLI `--json` 信封 `code` 严格一致）；纯 HTTP 协议错（如 401 未授权、404 路由不存在、Pydantic 422 请求体校验失败）不伪造退出码（省略 `code` 字段）。
  - 保留全部既有字段（`type`/`title`/`status`/`detail`/`instance`/`hint`/`checks`/`errors`），对现有前端 `parseProblem` 与测试 100% 向后兼容。
- **领域特例显式登记**（仅保留三处，不得再新增私有分支）：
  1. `IdempotencyConflictError`（虽继承 `FtwError(code=2)`）在 HTTP 边界固定映射 `409 + urn:ftflow:error:conflict`。
  2. `deploy_project` 的预检失败（码 10）保持 `422 + checks[]`；远端主机磁盘/环境预检（`_target_failure`）若为磁盘不足保持 `507`，其余预检统一归 `422 + checks[]`。
  3. 码 18 的主机指纹错按既有前缀常量细分 `ERROR_HOST_KEY_UNCONFIRMED` 与 `ERROR_HOST_KEY_MISMATCH`。

| 退出码 | 常量名 | 语义 | 统一 HTTP | Problem `type` URN | 备注 |
| --- | --- | --- | --- | --- | --- |
| 0 | `EXIT_OK` | 成功 | 200 / 201 / 202 | — | — |
| 2 | `EXIT_CONFIG` | 配置或 Spec 校验错误 | 422 | `urn:ftflow:error:validation` | `IdempotencyConflictError` 特例走 409 |
| 3 | `EXIT_PARSE` | 数据/审计解析失败 | 422 | `urn:ftflow:error:validation` | — |
| 4 | `EXIT_SOURCE` | 数据/模型来源不可达 | 502 | `urn:ftflow:error:upstream` | — |
| 5 | `EXIT_QUALITY_GATE` | 数据质量门未过 | 422 | `urn:ftflow:error:validation` | 统一收口 422（修订 architecture §9.4） |
| 6 | `EXIT_APPROVAL` | 需要人工审批（R4） | 409 | `urn:ftflow:error:approval-required` | 统一收口 409（修订 architecture §9.4）；有卡片时附 `approval_id` |
| 7 | `EXIT_RECOVERY` | 恢复/续训兼容性错误 | 409 | `urn:ftflow:error:conflict` | — |
| 8 | `EXIT_EXPORT` | 导出失败 | 409 / 422 | `urn:ftflow:error:conflict` | 目标目录非空等属客户端冲突，不再回 500 |
| 9 | `EXIT_RUNTIME` | 内部/运行失败（含 OOM） | 500 | `urn:ftflow:error:internal` | 仅限未预期故障或运行时崩溃 |
| 10 | `EXIT_PREFLIGHT` | 起跑/部署预检不过 | 422（远端空间不足 507） | `urn:ftflow:error:validation` | 附 `checks[]` 字段级清单（修订 architecture §9.4） |
| 11 | `EXIT_LEAK` | 评测集泄漏/缺分片（R2） | 409 | `urn:ftflow:error:conflict` | fail-closed 阻断 |
| 12 | `EXIT_VERIFY` | 生成物契约 G1–G5 破坏 | 422 | `urn:ftflow:error:validation` | — |
| 13 | `EXIT_REMOTE_UNREACHABLE` | 远端主机不可达 | 502 | `urn:ftflow:error:upstream` | 统一收口 502（修订 architecture §9.4） |
| 14 | `EXIT_BUDGET` | 蒸馏预算超限 | 422 | `urn:ftflow:error:validation` | 统一收口 422（修订 architecture §9.4，避免 402 非标语义） |
| 15 | `EXIT_TEACHER` | 教师 API 调用失败 | 502 | `urn:ftflow:error:upstream` | — |
| 16 | `EXIT_CONTAINER` | 容器运行时不可用 | 503 | `urn:ftflow:error:service-unavailable` | 临时基础设施不可用 |
| 17 | `EXIT_CONCURRENT` | 同工程/GPU 并发冲突（R6） | 409 | `urn:ftflow:error:conflict` | 含 `lost` 未回收任务 |
| 18 | `EXIT_FINGERPRINT` | 指纹/版本不符 | 502 | `urn:ftflow:error:upstream`（指纹细分专用 URN） | `unconfirmed` 可重试，`mismatch` 硬拒 |
| 30 | `EXIT_CONVERSATION_NOT_FOUND` | 会话或审批不存在 | 404 | `urn:ftflow:error:conversation-not-found` | 仅会话域 |
| 31 | `EXIT_INVALID_STATE` | 会话状态不允许该动作 | 409 | `urn:ftflow:error:invalid-state` | 仅会话域 |
| 32 | `EXIT_APPROVAL_DECIDED` | 审批已决策或已过期 | 409 | `urn:ftflow:error:approval-decided` | 仅会话域 |

> 注：`targets` 等既有路由若遇到损坏的本地状态文件，应抛 `FtwError(..., code=EXIT_RUNTIME)` 而非 `EXIT_CONFIG`，避免全局 handler 将服务端磁盘损坏误翻为 422。

### 2. 执行域 9 事件载荷形状收口

- **外层信封定型**：正式确认采用**扁平顶层 JSON 行**（与已上线的 `monitor.append_signal` 和 `_collect_job_signals` 一致），每行必填通用头字段：`seq: int`（1 起单调）、`event: str`（9 事件名枚举）、`at: str`（ISO-8601 UTC 秒级）、`job_id: str`、`project: str`；同步更正 ADR-0019 中的 `data` 嵌套示例，零破坏已落盘 `state/signals/*.jsonl`。
- **Schema 校验位置**：在 `src/ftflow/supervisor/monitor/evaluator.py`（并经 `supervisor/monitor/__init__.py` 公开导出）以 Pydantic 严格模型定义 9 类事件载荷（`SIGNAL_MODELS` / `validate_signal`）并在 `append_signal` 写盘前校验；`worker.py` 在 `_note_heal`、`_note_approval` 及重试退避调度点补齐 3 个事件的 `append_signal` 调用。

| `event` | 载荷专有字段（均与通用头 `seq/event/at/job_id/project` 同层） | 发射方 |
| --- | --- | --- |
| `train.milestone.epoch_done` | `epoch: int`, `epoch_float: float`, `total_epochs: float \| None`, `loss: float \| None`, `eval_loss: float \| None` | `monitor.evaluate_job` |
| `train.milestone.progress` | `pct: 25 \| 50 \| 75` | `monitor.evaluate_job` |
| `train.alert.metric` | `rule_id: str`, `signal: str`, `severity: "warn" \| "error"`, `message: str`, `suggestion: str`, `dedup_key: str`, `evidence: list[{path, line, text}]` | `monitor.evaluate_job`（将 `rules.py` 的 `evidence` 统一转为结构化列表） |
| `train.heal.applied` | `plan: list[{field, before, after, reason}]`, `recovery_ref: str` | `worker._note_heal`（接线补齐） |
| `train.heal.approval_required` | `reason: str`, `plan: list[{field, before, after}]`, `findings: list[Finding]`, `recovery_ref: str`, `approval_id: str \| None` | `worker._note_approval`（接线补齐） |
| `train.retry.scheduled` | `attempt: int`, `delay_s: int`, `reason: str` | `worker` 重试退避点（接线补齐） |
| `job.finished` | `status: "succeeded"`, `exit_code: 0`, `summary_ref: str` | `monitor.poll` |
| `job.failed` | `status: "failed"`, `exit_code: int \| None`, `error_ref: str` | `monitor.poll` |
| `job.lost` | `status: "lost"`, `reason: str` | `monitor.poll` |

### 3. `chat.db` `approvals.kind` 扩展 `'stop'` 的利弊评估与裁决

| 维度 | 扩展 `kind='stop'` | 保持 6 类不扩展 |
| --- | --- | --- |
| 安全性（R1） | 对话中由 LLM 推断的停止意图必须经人类点卡确认，彻底杜绝语义误判误杀长训练 | 仅靠 prompt 约束或二次纯文本反问，缺乏可审计的审批记录与跨端同步 |
| 紧急止损延迟 | 若所有停止都走卡片，会增加一轮确认延迟 | 人工点按钮或跑 CLI 立即生效 |
| SQLite 迁移成本 | SQLite 不支持原地修改 `CHECK`，需事务内重建 `approvals` 表并加 `PRAGMA user_version` 版本号 | 零 schema 变更 |

- **本期裁决（`defer_stop_ddl`，2026-12-03 已接受）**：
  1. **暂不动 `chat.db` 冻结 DDL**：保持 `approvals.kind` 既有 6 类约束 `('brief','collect','split','deploy','code','heal')` 不变，不在本期改 `src/ftflow/core/chat.py`；继续以 `src/ftflow/agent/tools.py` 中 `TOOL_TRAIN_STOP` 强制校验 `kind=deploy & payload.action == "stop"`（且 `TOOL_TRAIN_DEPLOY` 拒收 `action == "stop"` 卡片）守住对话侧停训审批边界（R1/R4）。
  2. **确定性人工入口不绕审批卡**：GUI「停止」按钮（带前端确认框）、CLI `ftflow stop <job_id>`、REPL 显式 `/stop` 命令保持直达 `train.stop`，确保紧急止损零延迟。
  3. **`kind='stop'` v1→v2 迁移留待后续独立窗口**：待独立数据库迁移窗口启动时，再按以下冻结预案在 `core/chat.py` 落地 `PRAGMA user_version`（v1 → v2）：
     - 迁移前对 `state/chat.db` 做只读快照备份 `state/chat.db.bak-v1`；
     - 在单个 `BEGIN IMMEDIATE` 事务内执行 `PRAGMA foreign_keys = OFF` → `CREATE TABLE approvals_v2 (... kind CHECK (kind IN ('brief','collect','split','deploy','code','heal','stop')) ...)` → `INSERT INTO approvals_v2 SELECT * FROM approvals` → `DROP TABLE approvals` → `ALTER TABLE approvals_v2 RENAME TO approvals` → 重建索引 `idx_approvals_conv_status` → `PRAGMA foreign_key_check` → `PRAGMA user_version = 2`；
     - 任意步骤失败自动 `ROLLBACK`，回滚只需还原备份文件；迁移完成后自然语言对话停训切换为 `approvals.kind = 'stop'`（payload：`{job_id, project, status, steps, elapsed_s, checkpoint_latest, grace_s}`，TTL 固定 5 分钟）。

### 被否方案

- **将 `state/signals/*.jsonl` 改为嵌套 `{"data": {...}}` 信封**：破坏既有已落盘日志与全部 `tests/test_monitor.py` 断言，需要双格式解析器，收益为零（AGENTS §5.1）。
- **把所有 HTTP 错误强行塞回 500 或让前端按中文 `detail` 子串分类**：脆弱且违反 RFC 9457 与 AGENTS §2.4 #2；统一 `EXIT_CODE_PROBLEM_MAP` + `code` 字段一处收口成本更低。
- **直接删掉 `approvals.kind` 的 `CHECK` 约束改为自由文本**：丢失数据库层最后一道契约护栏，拼写错误会静默落库；保持严格枚举 + 版本化迁移更安全。

## 后果

- `api/app.py` 后续落地时需补齐契约测试：遍历全部 21 个退出码断言 `(status, type, code)`，并同步更新 `architecture.md §9.4` 与 `09-contracts.md §6/§7`。
- `worker.py` 接入 3 个自愈/重试事件后，SSE `GET /api/projects/{name}/jobs/{job_id}/events` 即可完整回放全部 9 类执行事件，前端监控与对话回填共享同一事实源。
- 本期 `defer_stop_ddl` 零风险守住存量 `chat.db` 与 `TOOL_TRAIN_STOP` 审批防线；后续独立迁移窗口首次引入 `PRAGMA user_version` 后，任何列/约束演进均可复用同一幂等迁移骨架。

## 验收判据（GWT）

1. **REQ-M1-009（错误码统一与 `code` 透出）**：Given 任意路由抛出 `FtwError(code=c)`，When HTTP 返回 Problem Details 响应，Then `status`、`type`、`code` 与本 ADR 统一表逐项一致，且旧客户端忽略 `code` 时零报错。
2. **REQ-OPS-001（9 事件载荷一致）**：Given 触发里程碑、告警、白名单自愈、白名单外审批、重试与终态，When 读取 `state/signals/{job_id}.jsonl` 并经 `GET .../events` 消费，Then 全部 9 类事件均落盘并通过 Pydantic 载荷校验，且 `rules.py` 告警继续满足零杀进程断言。
3. **REQ-M1-009（`chat.db` 停训审批边界与后续迁移）**：本期（`defer_stop_ddl`）Given 既有 6 类 `approvals.kind` DDL 不变，When 调用 `TOOL_TRAIN_STOP`，Then 仅已批准且 `kind=deploy & payload.action == "stop"` 的卡片放行，其余返回码 6；后续独立窗口实施 `kind='stop'` 迁移时，Given 存量 v1 `chat.db` 含 6 类审批记录，When 执行迁移，Then 存量行零丢失、`PRAGMA foreign_key_check` 为空、新插入 `kind='stop'` 成功且非法 `kind` 仍被 `CHECK` 拒绝。
