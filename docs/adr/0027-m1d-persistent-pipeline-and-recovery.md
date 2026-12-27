REQ: REQ-RUN-101, REQ-RUN-102, REQ-RUN-103, REQ-RUN-104

# ADR-0027 M1-D 持久化一键流水线、实时监控曲线与崩溃自愈闭环

- 状态：已接受（2026-12-26）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/{jobs,lifecycle,pipelines,runner}.py`（`pipelines.py` 新建）、`src/ftflow/supervisor/{daemon,service,worker,recovery}.py`、`src/ftflow/supervisor/monitor/evaluator.py`、`src/ftflow/api/{app,common,routes_ops,routes_projects}.py`、`tests/{test_pipelines,test_api_pipelines,test_monitor,test_recovery,test_api_ops,test_supervisor_lifecycle,test_metrics}.py`（前两者新建）、`web/src/{App.tsx,styles.css}`、`web/src/lib/{api,chart,m1d_helpers}.ts`（后者新建）、`web/src/components/{MetricChart,LogsPanel,FriendlyErrorBanner,JobMonitorSection,HealApprovalCard,AutoPipelineBar}.tsx`（后三者新建）、`web/scripts/check_m1d_monitoring.mjs`（新建）
- 冻结文件（相对 `96930b0` 零改动）：`pyproject.toml`、`uv.lock`、`web/package.json`、`web/pnpm-lock.yaml`、`templates/project/*`、`src/ftflow/core/spec.py`、`tests/golden/project_schema.json`、`src/ftflow/core/assets/tutorial/raw.jsonl`
- 相关：`docs/spec/prd-v1.0.md`（`REQ-RUN-101~104`）、`docs/adr/0014-chat-session-store-and-sse.md`、`docs/adr/0019-signals-event-stream.md`、`docs/adr/0020-remote-heal-drift.md`、`docs/adr/0021-unified-error-codes-and-exec-events.md`、`docs/adr/0024-m1a-runtime-and-ui-hardening.md`、`docs/adr/0025-m1b-onboarding-settings-doctor-lifecycle.md`、`docs/adr/0026-m1c-data-workbench-and-visual-selector.md`；`AGENTS.md` §1.1、§2.4、§2.6（R1/R2/R4/R6/R7/R8/R9）、§3.1–§3.5、§4 #2、§5.1–§5.2、§6.0、§6.7 #6

## 背景

M1-A~C 打通了设置/体检/生命周期、安全 `.xlsx` 导入、数据工作台与可视化选型，但「训练监控与崩溃恢复（第 3 步，`REQ-RUN-101~104`）」仍存在以下结构性断点（全部经 `96930b0` 源码实测核对）：

1. **「一键开始（自动串联）」仅驻留浏览器内存（`REQ-RUN-101`）**：`web/src/App.tsx:386,860-1024,1739-1866` 的 `autoRun` 状态机与 `pollJobUntilTerminal` 完全依赖当前标签页的 React state 与 `AbortController`。刷新页面、关闭标签页或重启 `ftflow web` 进程后编排进度立即丢失，无法续推也无法查看历史阶段；`src/ftflow/api/app.py:241-332` 当前无 `lifespan` 后台推进循环。
2. **监控曲线缺 `eval_loss`/健康解读/总轮数，且存在全量读日志与 100/200 任务截断风险（`REQ-RUN-102`）**：
   - `src/ftflow/supervisor/monitor/evaluator.py:371-377,467` 经 `_read_log_lines` 与 `llamafactory.parse_metric_rows` 全量读取训练日志；`evaluator.py:539`（`limit=200`）、`src/ftflow/supervisor/service.py:358`（`limit=100`）、`src/ftflow/supervisor/daemon.py:75`（`limit=100`）均未复用已存在的 `jobs.active_jobs(root)`（`src/ftflow/core/jobs.py:419-431`）。
   - `src/ftflow/supervisor/worker.py:645-665` 收尾时未直接写入 `job.finished`/`job.failed` 信号；若未启动 `daemon.py`，`state/signals/{job_id}.jsonl` 缺少终态帧。
   - `src/ftflow/adapters/llamafactory.py:596-598` 的 `parse_metric_series` 被 `tests/test_llamafactory.py:70-87` 与 `tests/test_metrics.py:82-92` **显式锁定为纯训练点（不含 `eval_loss`）**；而 `llamafactory.parse_metric_rows`（`llamafactory.py:591-593`）已包含 `loss`、`eval_loss`、`learning_rate`、`epoch`、`grad_norm`、`tokens_per_s`。
   - `src/ftflow/core/runner.py:1053-1075` 的 `job_series` 仅输出 `loss` 与 `vram`；`src/ftflow/api/common.py:516-553` 的 `job_metrics_fast` 缺少 `total_epochs` 与 `vram_total_mib`；`src/ftflow/api/routes_projects.py:608-616` 的 `GET /api/projects/{name}/jobs/{job_id}` 未返回基于 `rules.evaluate` 的中文 `health` 解读、`error_report` 与 `pending_approval`。
3. **OOM 自愈次数/退避未收紧、MPS 仍暴露 `method_qlora`、缺 `switch_model` 且审批流未接前端（`REQ-RUN-103`）**：
   - `src/ftflow/core/spec.py:141-143` 默认 `Restart.max = 3`、`backoff_s = [10, 30, 60]`；`src/ftflow/supervisor/worker.py:563-591` 直接按 `settings.restart_max` 循环且在耗尽 `restarts >= settings.restart_max` 时走 `_mark_exhausted` 而非触发 `train.heal.approval_required`，与 `AGENTS.md §3.5 #5` 及 `src/ftflow/agent/tools.py:96`（`RECOVERY_ATTEMPTS_LIMIT = 2`、`30s/120s` 退避）不一致。
   - `src/ftflow/supervisor/recovery.py:251-267,293-333` 未传入硬件 `accelerator`，导致 MPS 环境仍生成 `method_qlora` 越界选项（违背 `llamafactory.UNSUPPORTED_COMBINATIONS` at `llamafactory.py:326-331`）；`_out_of_whitelist_options` 缺少基于 `selector.MODEL_CATALOG` 的 `switch_model` 方案；`_apply_single_fix`（`recovery.py:677-701`）与 `_recipe_values`（`recovery.py:490-526`）不支持 `model.id`。
   - `recovery.decide_approval`（`recovery.py:858-906`）仅写 `recovery.json`，未写入 `agent/audit/<name>.jsonl`、`job_events` 与 `state/signals/{job_id}.jsonl`；`src/ftflow/api/routes_ops.py:130-170` 缺少 `GET /jobs/{job_id}/recovery` 与可选 `rerun: bool = False` 立即重跑能力；`tests/test_api_ops.py:303,416` 锁定了省略 `option_id` 时的旧幂等指纹 `{"job_id": JOB_ID, "approved": True}`。
4. **日志面板功能单薄、无鉴权下载且残留 `window.confirm`（`REQ-RUN-104`）**：`web/src/components/LogsPanel.tsx` 仅展示纯文本 `<pre>`，缺少自动滚动开关、关键字筛选、错误行高亮与鉴权 Blob 下载；`web/src/lib/api.ts` 缺少 `streamJobEvents`（命名 SSE + `Last-Event-ID`）与 `downloadJobLog`；`web/src/components/FriendlyErrorBanner.tsx` 不可关闭且仅支持单快捷按钮；`web/src/App.tsx:1090` 的 `stopRunning` 仍使用浏览器原生 `window.confirm`；`web/src/styles.css:471-490` 缺少 `.pill.lost`。

## 决策

```mermaid
flowchart TB
    subgraph Web["Web 控制面 (web/src/)"]
        APB["AutoPipelineBar.tsx"]
        JMS["JobMonitorSection.tsx"]
        HAC["HealApprovalCard.tsx"]
        MC["MetricChart.tsx / LogsPanel.tsx / FriendlyErrorBanner.tsx"]
        API["lib/api.ts (streamJobEvents + downloadJobLog)"]
        HLP["lib/m1d_helpers.ts (zero-import)"]
    end
    subgraph APIPy["FastAPI 层 (src/ftflow/api/)"]
        APP["app.py (lifespan background loop)"]
        OPS["routes_ops.py (pipelines + recovery + heal/decision)"]
        PRJ["routes_projects.py (GET /jobs/{id} + /logs/download)"]
    end
    subgraph Sup["Supervisor 层 (src/ftflow/supervisor/)"]
        DMN["daemon.py (poll + advance_pipelines)"]
        WRK["worker.py (OOM <=2 cap + direct terminal signals)"]
        REC["recovery.py (MPS ban + switch_model + audit/signal)"]
        EVL["monitor/evaluator.py (64KB tail + active_jobs)"]
    end
    subgraph Core["领域核心 (src/ftflow/core/)"]
        PIP["pipelines.py (PipelineExecutors + atomic claim)"]
        JBS["jobs.py (state/jobs.db pipelines table)"]
        LIF["lifecycle.py (trash/restore/purge hooks)"]
        RUN["runner.py (job_series via parse_metric_rows)"]
    end

    APB --> OPS
    JMS --> API & MC & HLP
    HAC --> OPS & HLP
    APP -. "inject full executors" .-> PIP
    DMN -. "inject local executors" .-> PIP
    OPS --> PIP & REC & PRJ
    PRJ --> RUN & EVL
    PIP --> JBS & LIF
    WRK --> REC & EVL & JBS
```

*图 1：M1-D 持久化流水线、实时监控曲线与崩溃自愈分层架构（触发：`REQ-RUN-101~104` / `ADR-0027`；严守 `scripts/fitness_check.sh` 零反向依赖）*

```mermaid
stateDiagram-v2
    [*] --> queued: "POST /pipelines"
    queued --> running: "claim (atomic UPDATE)"
    running --> running: "recommend -> build -> audit -> train"
    running --> paused: "code 6 (approval required)"
    running --> failed: "error / code 11 / code 17 / build failed"
    queued --> cancelled: "POST /pipelines/{id}/cancel"
    running --> cancelled: "POST /pipelines/{id}/cancel (R1 no kill)"
    paused --> cancelled: "POST /pipelines/{id}/cancel"
    running --> succeeded: "train job dispatched"
    paused --> [*]
    failed --> [*]
    cancelled --> [*]
    succeeded --> [*]
```

*图 2：持久化流水线状态机（R1 保证取消流水线绝不强杀已启动后台任务）*

### 决策 1（已拍板）：`state/jobs.db` 新增 `pipelines` 表与双驱动幂等推进（`REQ-RUN-101`）

- **单库扩展、零新依赖**：不引入独立 SQLite 文件或外部队列，直接复用 `src/ftflow/core/jobs.py` 的 `state/jobs.db`。
- **`pipelines` 表结构与原地迁移**：
  - 在 `jobs.py` 新增 `PIPELINES_SCHEMA`、`MIGRATIONS["pipelines"]` 与 `PIPELINES_INDEX_STATEMENTS`，**严格保持 `_connect()` 中建表 → `_ensure_columns()` → 建索引的顺序**（`jobs.py:229-234`），确保老库原地升级不因缺列建索引失败。
  - 列定义：
    ```sql
    CREATE TABLE IF NOT EXISTS pipelines (
        id               TEXT PRIMARY KEY,
        project          TEXT NOT NULL,
        target           TEXT NOT NULL DEFAULT 'local',
        mode             TEXT NOT NULL,              -- 'build' | 'recommend'
        status           TEXT NOT NULL,              -- 'queued' | 'running' | 'paused' | 'succeeded' | 'failed' | 'cancelled'
        current_step     TEXT,                       -- 'recommend' | 'build' | 'audit' | 'train' | NULL
        steps_json       TEXT NOT NULL,              -- JSON: {"recommend":..., "build":..., "audit":..., "train":...}
        build_job_id     TEXT,
        train_job_id     TEXT,
        status_message   TEXT,
        error_code       INTEGER,
        error_detail     TEXT,
        error_hint       TEXT,
        deploy_checks_json TEXT,
        claim_owner      TEXT,
        claim_until      TEXT,
        created_at       TEXT NOT NULL,
        updated_at       TEXT NOT NULL,
        finished_at      TEXT,
        archived_at      TEXT,
        trash_id         TEXT
    )
    ```
  - 索引：`idx_pipelines_project_created ON pipelines (project, created_at)`、`idx_pipelines_status_claim ON pipelines (status, claim_until)`、`idx_pipelines_trash_id ON pipelines (trash_id)`。
- **生命周期与幂等作用域（`core/jobs.py:500-526`、`core/lifecycle.py`）**：
  - `_EXACT_PROJECT_SCOPE_PREFIXES` 新增 `"pipeline:start:"`（启动作用域 `f"pipeline:start:{name}"`）。
  - 取消作用域固定为 `f"pipeline_cancel:{pipeline_id}"`，由 `clear_project_idempotency(..., archived_pipeline_ids=())` 与 `stop:{jid}`/`heal:{jid}` 同口径精确清理（零 slug 碰撞风险）。
  - `lifecycle._ensure_no_active_jobs` 同步拦截 `pipelines.active_project_pipelines(root, slug)`（存在 `queued`/`running` 流水线时抛 `EXIT_CONCURRENT=17`）。
  - `trash_project` / `restore_project` / `purge_trash` 同步调用 `archive_project_pipelines` / `restore_project_pipelines` / `mark_project_pipelines_purged`（并在 `_rollback_trash` / `_rollback_restore` 逆序回滚），`meta.json` 增记 `archived_pipeline_ids`。
- **分层合规（`scripts/fitness_check.sh`）**：
  - `src/ftflow/core/pipelines.py` **严禁 import `api`/`supervisor`/`deploy`/`agent`/`runtime`/`cli`**，定义 `PipelineExecutors` 回调协议（`apply_recommend`、`start_build`、`run_audit`、`start_train`、`dispatch_train`）。
  - `supervisor/daemon.py`（当前零 `deploy` import）仅注入本地执行体；`target != "local"` 的远端流水线在 `dispatch_train is None` 时**跳过认领**，留由 `ftflow web` 驱动。
  - `api/app.py` 新增 FastAPI `lifespan` 后台循环（间隔 `PIPELINE_POLL_INTERVAL_S = 2.0`），注入含远端 `dispatch_train` 的完整 `PipelineExecutors`（保持 `create_app` 原有 5 个参数不变，符合 `AGENTS.md §4 #2`）；**空工作区未存在 `state/jobs.db` 时跳过轮询（零建库副作用）**；退出时 `task.cancel()` 并吞 `CancelledError`，绝不强杀在跑训练任务（R1）。
- **双驱动原子认领与锁安全（`advance_pipelines(root, executors)`）**：
  - 租约 `CLAIM_LEASE_S = 60`。先短查询列出 `archived_at IS NULL AND status IN ('queued','running') AND (claim_until IS NULL OR claim_until <= ?)` 的候选，再用 `BEGIN IMMEDIATE` 单条条件 `UPDATE pipelines SET status='running', claim_owner=?, claim_until=?, updated_at=? WHERE id=? AND archived_at IS NULL AND status IN ('queued','running') AND (claim_until IS NULL OR claim_until <= ?)` 以 `rowcount == 1` 抢占。
  - **提交并关闭 DB 连接后再执行步骤**：严禁在 SQLite 事务内或持有 `project_lock` 期间调用 `start_detached`/`dispatch_train`/`apply_recommendation`/`audit_overlaps`。
  - 幂等不重提：`build` 阶段先检查 `build_job_id`；非空时只轮询 `jobs.get_job` 终态，绝不二次起构建。`train` 阶段先检查 `train_job_id`；非空直接落 `succeeded`。任一步抛 `FtwError`：码 `6`（`EXIT_APPROVAL`）→ `paused`，其余 → `failed` 并落 `error_code`/`error_detail`/`error_hint`（`PreflightFailedError` 同步落 `deploy_checks_json`）；每次落态清空 `claim_owner`/`claim_until`。
  - `POST /api/projects/{name}/pipelines/{pipeline_id}/cancel` 仅原子置 `status='cancelled'`（R1 不杀已启任务）。

### 决策 2（已拍板）：冻结模板下的实时监控、64 KiB 尾窗与终态直写（`REQ-RUN-102`）

- **冻结 `templates/project/*`**（保持 `paths.template_hash()` 不变），全部增强落在控制面与执行面。
- **保护 `parse_metric_series` 契约，改用 `parse_metric_rows`**：
  - `tests/test_llamafactory.py:70-87` 与 `tests/test_metrics.py:82-92` 明确要求 `llamafactory.parse_metric_series` 仅返回含 `loss` 的训练点。因此**不改变 `parse_metric_series` 现有返回语义**。
  - `src/ftflow/core/runner.py:1053-1075` 的 `job_series` 改为调用 `llamafactory.parse_metric_rows(root / source.log_path)`，过滤非有限浮点（防 FastAPI JSON 序列化崩溃，但保留 `parse_metric_rows` 对 `NaN`/`Inf` 的原始输出供 `rules._nan_loss` 检测！），返回：`loss`、`vram`、`eval_loss`、`lr`（来自 `learning_rate`）、`grad_norm`、`epoch`（以及 `eval_loss` 对齐用的 `eval_epoch`）。
- **64 KiB 尾窗与无截断 `active_jobs()`**：
  - `src/ftflow/adapters/llamafactory.py` 暴露 `parse_metric_rows_text(text: str)`；`src/ftflow/core/logs.py` 复用 `TAIL_BYTES = 64 * 1024` 暴露 `read_tail_text(path: Path, limit: int = TAIL_BYTES) -> tuple[str, bool]`（若 `size > limit`，从 `size - limit` 读起并丢弃首条半截行，返回 `(text, truncated)`）。
  - `monitor/evaluator.py` 改用 `read_tail_text` + `parse_metric_rows_text`（单任务单轮内存封顶 64 KiB）；日志未截断时（`< 64 KiB`）行号保持 100% 精确，截断时以尾窗内相对行号标注（不爆内存）。
  - `evaluator.py:539`、`service.py:358`、`daemon.py:75` 统一改调 `jobs.active_jobs(root)`（无 `LIMIT` 截断、`jobs.db` 不存在时零副作用）：
    - `daemon.managed_jobs` 与 `service.reap` 仍跳过 `lost`（`job.status != "running"`）；
    - `service.reap` 额外扫描 `state/jobs/*.pid` 清理已终态任务的残留 `.pid` 文件（不再依赖 `list_jobs(limit=100)` 覆盖终态任务）。
- **`worker.py` 终态信号直写与去重**：
  - `worker.py:652-660`（当 `finished` 为 `True`，即 worker 自身赢得 `jobs.mark_finished` 迁移时）直接调用 `monitor.append_signal` 写 `EVENT_JOB_FINISHED`（`exit_code == 0`）或 `EVENT_JOB_FAILED`（`exit_code != 0`）。
  - `monitor/evaluator.py:494-530` 的 `_emit_terminal_signal` 在写入前检查 `read_signals(root, job.id)` 是否已含 `JOB_TERMINAL_EVENTS`，若已存在则跳过（保证双写路径至多一条终态信号，`tests/test_monitor.py:402-432` 保持全绿）。
  - 已知测试口径更新：`tests/test_recovery.py:499`（断言停下等审批时不含 `EVENT_RETRY`）同步更新期望信号序列为 `[monitor.EVENT_HEAL_APPROVAL, monitor.EVENT_JOB_FAILED]`，使 SSE 流在审批卡发出后收到完整终态帧。
- **按需健康解读与扩展指标**：
  - `api/common.py:job_metrics_fast` 增量返回 `total_epochs`（复用已传入的 `total_epochs`）与 `vram_total_mib`（读取 `hardware.load_cached("local")` 在 `accelerator == "cuda"` 时的总量，吞 `(FtwError, OSError)`）。
  - `api/routes_projects.py:608-616`（`GET /api/projects/{name}/jobs/{job_id}`）按需对 64 KiB 日志尾跑 `rules.evaluate` 生成 `health: {status, summary, alerts}`：有告警按最高严重度取 `"error"`/`"warn"` 与首条中文 `message`；无告警且有 `loss` 趋势时，末点 `<` 首点输出 `"损失稳步下降，训练正常"`，否则 `"训练正常运行中"`；无指标点输出 `status="unknown", summary="暂无指标采样"`。同时透出脱敏后的 `error_report`（`run_dir/error.json`）与 `pending_approval`（`recovery.pending_approval(run_dir)`）。

### 决策 3（已拍板）：冻结 `spec.py` 下的 OOM `<=2` 次自愈上限、MPS 禁 `qlora` 与 `switch_model` 重跑（`REQ-RUN-103`）

- **冻结 `src/ftflow/core/spec.py` 与 `tests/golden/project_schema.json`**。
- **OOM 自动自愈硬上限 `<= 2` 次与 `30s/120s` 退避（对齐 `AGENTS.md §3.5 #5` 与 `agent/tools.py:96`）**：
  - 在 `supervisor/worker.py` 定义 `OOM_HEAL_MAX_RETRIES = 2` 与 `OOM_HEAL_BACKOFF_S: tuple[int, ...] = (30, 120)`。
  - 非 OOM 瞬时崩溃继续沿用 `settings.restart_max` 与 `settings.backoff_at(restarts)`（不破 `tests/test_supervisor_lifecycle.py`）。
  - OOM 证据命中时：统计当前任务已执行过的白名单自愈次数 `oom_heals`（读 `recovery.count_oom_heals(run_dir)` + `job_events` 自愈数取最大）：
    - `oom_heals < OOM_HEAL_MAX_RETRIES` 且 `restarts < settings.restart_max` 且 `not plan.requires_approval`：执行白名单修复；退避优先取 `OOM_HEAL_BACKOFF_S[min(oom_heals, 1)]`（若工程 `runtime.restart.backoff_s` 全部显式为 `0`，如快速单测 `tests/test_recovery.py:405,461`，尊重 `0`）。
    - **一旦 `oom_heals >= OOM_HEAL_MAX_RETRIES`（或 `restarts >= settings.restart_max > 0` 且命中 OOM 证据）**：调用 `recovery.exhausted_plan(...)` 构造 `requires_approval=True` 与排序后的 `options`（保留 `method_lora`/`method_qlora` 首选序以兼容既有测试），调用 `_note_approval(...)` 写 `recovery.json`、`job_events` 并发射 `train.heal.approval_required`，随后返回 `recovery.EXIT_APPROVAL`（6）。
    - `settings.restart_max == 0` 维持零重启旧契约（`tests/test_supervisor_lifecycle.py:633`）。
- **MPS 禁用 `method_qlora`（双重防线）**：
  - `recovery._method_option(method, *, accelerator=None)` 在 `accelerator == "mps"` 时禁止生成 `method_qlora`；`recovery.plan_fix` 与 `recovery.exhausted_plan` 均透传 `accelerator`。
  - `recovery.decide_approval` 与 `apply_plan` 在落盘前校验目标硬件：若 `accelerator == "mps"` 且 `fix.field == "method"`、`fix.after == "qlora"`，直接抛 `EXIT_CONFIG`（422）。
- **新增 `switch_model` 方案（源于 `selector.MODEL_CATALOG`）**：
  - `RecoveryOption` 新增可选字段 `download_gb: float | None = None`（`option_to_dict` 非 `None` 时输出）。
  - `_switch_model_option(current_model_id, *, profile=None)` 从 `selector.MODEL_CATALOG` 挑选 `params_b < selector.params_b_of(current_model_id)` 的最大可行模型（同 `series` 优先，否则按 `chinese_score` 降序），生成 `id="switch_model"`、`requires_new_run=True`、`fixes=(Fix("model.id", current_model_id, candidate.id, ...),)`，文案明确标注预计下载体积 `download_gb` 与 R8/R9「须新建 `exp-NNN+1` 运行」。**置于 `reduce_cutoff` 之后**，不改变既有测试对 `options[0]` 的顺序断言。
  - `_validate_fix` 支持 `"model.id"`（通过 `models.is_safe_hub_id` 校验）；`_apply_to_spec` 更新 `raw["model"]["id"]`；`_recipe_values` 映射 `"model.id"` → `"model_name_or_path"`。
- **审计、事件、信号与 9 事件契约保全**：
  - `recovery.decide_approval`（参数保持 `<= 5`，从 `project_dir` 推断 `root` 或经可选 `ApprovalContext`/选项传递）在批准成功后依次追加：`agent/audit/<name>.jsonl`（`lifecycle.append_project_audit`）、`job_events`（若任务行在库中）与 `state/signals/{job_id}.jsonl` 的 `monitor.EVENT_HEAL_APPLIED`；驳回时追加 `agent/audit/<name>.jsonl` 与 `job_events`（**严守 `ADR-0019/0021` 的 9 事件 `ALL_SIGNAL_EVENTS` 契约，不新增第 10 类信号事件**，避免破坏 `tests/test_monitor.py:411`）。
  - 新增 `recovery.read_recovery_state(root, project_dir, job)` 供 `GET /api/projects/{name}/jobs/{job_id}/recovery` 只读返回待审批卡、证据、历史尝试与 `oom_heal_count`/`max_oom_heals=2`。
- **`POST /api/projects/{name}/jobs/{job_id}/heal/decision` 兼容与显式重跑**：
  - `HealDecisionRequest` 新增 `rerun: bool = False`。
  - **幂等指纹兼容（保护 `tests/test_api_ops.py:303,416`）**：仅当 `payload.rerun` 为真时才向 `fp_payload` 写入 `"rerun": True`；省略或 `False` 时与历史指纹逐字节一致。
  - 当 `approved=True` 且 `rerun=True` 时，配置落盘提交后再经 `ctx.executors` 启动新 `exp-NNN+1`（远端任务走 `dispatch.alias_of` + `dispatch_train(..., detach=True)`，本机走 `runner.describe_train` + `start_detached`）。**若新任务因 R6 锁冲突（码 17）、预检（码 10）或远端不可达（码 13）失败，不回滚已批准配置且不释放幂等键**，返回 HTTP `200` 附 `rerun_job: None` 与 `rerun_error: {code, message, hint}`。

### 决策 4（已拍板）：鉴权脱敏日志下载、前端命名 SSE 与无阻塞 UI 确认（`REQ-RUN-104`）

- **`GET /api/projects/{name}/jobs/{job_id}/logs/download`**：
  - 受 `app.py:258-266` 既有 `require_token` 中间件保护（`guarded=True` 未带令牌返 `401`）。
  - 校验 `project_dir`、`job_payload`、`_safe_log_path` 及 `lifecycle.assert_no_symlink_chain`；文件缺失返 `404`。
  - 逐行流式读取（O(1) 内存，避免机密跨块被截断）并经 `scrub_with_secrets` 擦除工作区绝对路径与全部已知密钥后输出 `StreamingResponse`；响应头设 `Content-Disposition: attachment; filename="<sanitized>.log"`（仅保留 `[A-Za-z0-9._-]+`，兜底 `"job.log"`）、`Cache-Control: no-store`、`media_type="text/plain; charset=utf-8"`。
- **前端 SSE 与下载（`web/src/lib/api.ts`）**：
  - 保留 `errorText()`（`api.ts:49-55`）与 `streamJobLogs`（`api.ts:1284-1316`）原契约不变。
  - 参照 `web/src/lib/chat.ts:240-316` 新增 `streamJobEvents(name, jobId, token, handlers, signal)`：`fetch` + `Authorization: Bearer <token>` + `Last-Event-ID` 头与 `?last_event_id=` 游标 + `event:`/`id:`/`data:` 解析 + 有界退避重连 + 终态帧立即收流。
  - 复用 `api.ts:2528-2574` 已有 `isSafeDownloadFilename` / `parseContentDispositionFilename` 实现 `downloadJobLog(name, jobId, token)`（Blob 下载后延时 revoke URL）。
- **组件解耦与静态守卫**：
  - 新增零 `import` 纯逻辑模块 `web/src/lib/m1d_helpers.ts`（状态中文标签、健康徽章映射、日志筛选与错误行判定、进度/ETA 计算、恢复选项提示），满足 Node 22 原生可擦除 TS 语法。
  - `web/src/lib/chart.ts` 保留 `bounds`/`toPolyline` 原样不变，增量导出双序列布局与悬停最近点计算。
  - `MetricChart.tsx` 增量支持 `eval_loss` 叠加折线与悬停读数；`LogsPanel.tsx` 增量支持自动滚动开关、关键字筛选、错误行高亮与 Blob 下载；`FriendlyErrorBanner.tsx` 增量支持 `onDismiss` 与第二快捷动作按钮；`web/src/styles.css` 纯令牌新增 `.pill.lost` 等样式。
  - 新增兄弟组件 `JobMonitorSection.tsx`、`HealApprovalCard.tsx`、`AutoPipelineBar.tsx`；在 `App.tsx` `#step-3` 与顶部自动串联栏接入，替换 `App.tsx:1090` 的 `window.confirm` 为页内/弹窗确认；报错以当前视口可见且可关闭通知展示并带「直达日志」「前往数据修复」快捷按钮；完整保留 M1-A/M1-B/M1-C 全部既有锚点（零裸 `✓`/`✗`、全量 `.tsx` 零 `#hex`/`rgba?(`、零 `any`）。

## 被否方案

- **新建独立 `pipelines.db` 或引入 Celery/Redis**：违背 `AGENTS.md §5.1` 极简阶梯与 R4 零新依赖要求；复用 `state/jobs.db` 即可与 Job 同事务边界、同归档机制管理。
- **直接修改 `llamafactory.parse_metric_series` 混入 `eval_loss`**：会直接破坏 `tests/test_llamafactory.py:70` 与 `tests/test_metrics.py:82` 已锁定的纯训练点契约；改为 `runner.job_series` 调用已有的 `parse_metric_rows`。
- **在 `core/pipelines.py` 中直接 import `supervisor.service` 或 `deploy.dispatch`**：触发 `scripts/fitness_check.sh` 反向依赖失败；改为 `PipelineExecutors` 回调注入，远端流水线仅由持有 `dispatch_train` 的 `ftflow web` 驱动。
- **在 `supervisor/monitor/evaluator.py` 新增第 10 类 `train.heal.rejected` 信号事件**：破坏 `ADR-0019/0021` 严格的 9 事件契约与 `tests/test_monitor.py:411`；驳回仅写 `agent/audit/<name>.jsonl` + `job_events`。
- **修改 `src/ftflow/core/spec.py` 将 `Restart.max` 默认改成 2**：触犯冻结文件约束且改变历史 Spec 契约；改为在 `worker.py` 对 OOM 路径独立施加 `OOM_HEAL_MAX_RETRIES = 2` 与 `(30, 120)` 退避。
- **在 `heal/decision` 重跑失败（码 17）时回滚已批准配置**：配置修改已被人工批准且重跑属于独立的第二阶段；返回 `applied` + `rerun_error` 并保留幂等绑定更符合预期。
- **用裸 `<a href>` 下载日志**：`guarded=True` 时必返 `401` 且绕过文件名安全校验；改为鉴权 `fetch` → Blob URL。
- **继续保留 `App.tsx:1090` `window.confirm` 或把监控 UI 堆入 `App.tsx`**：原生弹窗打断体验且不可样式化，堆入巨型文件增加回归风险；改为兄弟组件与页内确认。

## 后果与回滚

- **正面后果**：一键串联在浏览器刷新/关页/`ftflow web` 重启后仍幂等续推；监控具备 64 KiB 尾窗保护、无截断 `active_jobs()`、终态直写、`eval_loss` 叠加与悬停读数、中文健康解读及脱敏 Blob 日志下载；OOM 自愈严格封顶 `<= 2` 次（`30s/120s`），耗尽即出排好序的审批卡片（含 MPS 禁 `qlora` 与 `switch_model`）并支持「仅应用」/「应用并立即重跑」；全站消除 `window.confirm`。
- **兼容性影响**：冻结文件（`pyproject.toml`/`uv.lock`/`web/package.json`/`web/pnpm-lock.yaml`/`templates/project/*`/`spec.py`/`project_schema.json`/`tutorial/raw.jsonl`）零变更；`parse_metric_series`、`errorText`、`streamJobLogs`、`bounds`/`toPolyline` 与无 `rerun` 时的 `heal/decision` 指纹均保持向后兼容。`tests/test_recovery.py:499` 需随终态直写更新期望信号列表为 `[EVENT_HEAL_APPROVAL, EVENT_JOB_FAILED]`。
- **风险与约束**：`advance_pipelines` 必须在双驱动并发测试下验证原子认领绝不重复建 Job；`ftflow web` lifespan 退出不得误杀后台训练；`heal/decision` 必须覆盖 R6（码 17）重跑失败不回滚已应用配置。
- **回滚**：6 个任务独立提交，可按任务 `git revert <commit>`；`pipelines` 表为只增表，回滚代码后旧逻辑可安全忽略该表且不破坏 `jobs`/`job_events`/`idempotency`。

## 验收判据（GWT）

1. **`REQ-RUN-101`**：Given 浏览器启动一键串联流水线（`build` 或 `recommend` 模式），When 刷新页面、关闭重开标签页或重启 `ftflow web` 进程（以及 `daemon.py` 与 `ftflow web` 并发轮询），Then 服务端 `state/jobs.db` 保留阶段状态且原子认领确保 `build_job_id`/`train_job_id` 绝不重复提交；`cancel` 不强杀在跑任务（R1）；回收站归档/恢复/彻底删除同步作用于 `pipelines` 并拦截活跃流水线删除（码 17）。
2. **`REQ-RUN-102`**：Given 存在 >200 条历史任务与超过 64 KiB 的训练日志（含 `loss`/`eval_loss`/`learning_rate`/`grad_norm`/`epoch`），When 轮询 `monitor.poll`、调 `GET /api/projects/{name}/jobs/{job_id}` 并打开 `JobMonitorSection`，Then `active_jobs()` 无漏扫、尾窗读取不超 64 KiB、`worker.py` 退出直写终态信号且与 `daemon` 去重、`parse_metric_series` 仍纯训练点、`job_series` 返回 `eval_loss`/`lr`/`grad_norm`/`epoch` 且过滤 NaN/Inf、`job_metrics_fast` 返回 `total_epochs`/`vram_total_mib`、详情返回中文 `health` 解读、`MetricChart` 支持 `eval_loss` 叠加与悬停读数、`.pill.lost` 正确着色。
3. **`REQ-RUN-103`**：Given 默认 `spec.py`（`Restart.max=3`）任务持续 OOM，When 触发第 1/2 次自愈与第 3 次 OOM（及 MPS 硬件场景），Then 自动自愈严格 `<= 2` 次（默认配置退避 `30s`/`120s`），耗尽后发射 `train.heal.approval_required` + 排序 `options`（MPS 无 `method_qlora`，含带 `download_gb` 与 `requires_new_run=True` 的 `switch_model`）；`HealApprovalCard` 接入 `streamJobEvents` 与 `heal/decision`，提供「仅应用配置」与「应用并立即重跑」，批准写审计/`job_events`/`train.heal.applied`；省略 `rerun` 保持旧指纹；重跑遇码 17 优雅返回 `applied` + `rerun_error`。
4. **`REQ-RUN-104`**：Given `guarded=True` 与含密钥的失败任务日志，When 点击下载日志、筛选错误行或触发错误通知，Then 未鉴权下载返 `401`，鉴权 Blob 下载流式脱敏密钥与绝对路径且文件名安全；日志面板具备自动滚动开关、关键字筛选与错误行高亮；报错在当前视口可见可关闭并附「直达日志」「前往数据修复」；`App.tsx` 零 `window.confirm`；全部 `check_*.mjs` 与后端门禁退出码 0。
