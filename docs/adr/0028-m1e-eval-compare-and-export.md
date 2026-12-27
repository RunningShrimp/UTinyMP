REQ: REQ-EVAL-101, REQ-EVAL-102, REQ-EXP-101, REQ-EXP-102, REQ-EXP-103

# ADR-0028 M1-E 评测对比与 LLM Judge、流式双路试聊及模型导出/独立工程验收

- 状态：已接受（2026-12-26）
- 决策者：rs + AI 审查
- 影响范围：`templates/project/{eval.py.tpl,serve/app.py.tpl}`（仅此两份模板解冻）、`src/ftflow/core/{eval_report,llama_cpp,model_export,runner,data_workbench,sweep,jobs}.py`（前两者新建）、`src/ftflow/supervisor/{service,worker}.py`、`src/ftflow/runtime/model_export_cli.py`（新建）、`src/ftflow/api/{app,common,routes_projects,routes_playground,routes_data,routes_export}.py`（`routes_export.py` 新建）、`tests/{test_eval,test_eval_judge,test_playground_stream,test_llama_cpp,test_model_export,test_api_export,test_api_onboarding}.py`（按任务新增/扩展）、`web/src/{App.tsx,styles.css}`、`web/src/lib/{api,m1e_helpers}.ts`（后者新建）、`web/src/components/{DataReports,PlaygroundPanel,EvalComparePanel,PlaygroundTurnView,PlaygroundSnippets,ExportDeployPanel,LlamaCppConfirmModal,DevExportCard,Icons}.tsx`（新增兄弟组件）、`web/scripts/{check_m1b_onboarding.mjs,check_m1e_eval_export.mjs}`（前者仅更新 `:377` 过时占位断言）
- 冻结文件（相对 `ac6a64e` 零改动）：`pyproject.toml`、`uv.lock`（35 包）、`web/package.json`、`web/pnpm-lock.yaml`、`templates/project/*`（除 `eval.py.tpl` 与 `serve/app.py.tpl` 外全部冻结）、`src/ftflow/core/spec.py`、`tests/golden/project_schema.json`、`src/ftflow/core/assets/tutorial/raw.jsonl`
- 相关：`docs/spec/prd-v1.0.md`（`REQ-EVAL-101~102`、`REQ-EXP-101~103`、`§8.3 #11` / `OQ-01`）、`docs/adr/0023-model-weight-export-and-env-doctor.md`、`docs/adr/0024-m1a-runtime-and-ui-hardening.md`、`docs/adr/0025-m1b-onboarding-settings-doctor-lifecycle.md`、`docs/adr/0026-m1c-data-workbench-and-visual-selector.md`、`docs/adr/0027-m1d-persistent-pipeline-and-recovery.md`；`AGENTS.md` §1.1、§1.3、§2.1–§2.6（R1/R2/R4/R5/R6/R12）、§3.1–§3.6（G1–G6）、§4 #2、§5.1–§5.2、§6.0

## 背景

M1-A~D 已打通引导设置/体检/回收站、安全 `.xlsx` 数据工作台、五系列模型目录与选型、持久化流水线、实时监控曲线与 OOM 审批自愈，但「第 4 步评测验证（`REQ-EVAL-101~102`）」与「第 5 步导出使用（`REQ-EXP-101~103`、`OQ-01`）」仍存在以下实测断点（全部基于 `ac6a64e` 源码核对）：

1. **评测截断于 48 token、丢弃多轮/系统上下文，缺少中文解读与 LLM Judge（`REQ-EVAL-101`）**：
   - `templates/project/eval.py.tpl:50` 硬编码 `MAX_NEW_TOKENS = 48`，无 `--max-new-tokens` 参数；`split_messages`（`eval.py.tpl:253-261`）只保留最后一个 `user`/`assistant` 文本，丢失 `system` 与前置多轮历史。
   - `src/ftflow/api/routes_projects.py:98-102,1019-1027` 的 `EvalRequest` 仅接受 `adapter`，且未校验 `adapter_config.json` 与符号链接链；平台无 `GET /api/projects/{name}/adapters` 列表接口。
   - `src/ftflow/core/data_workbench.py:452-470`（由 `routes_data.py:668-675` 调用）仅返回原始 `evaluation`，无中文指标含义/升降优劣/典型进步退步样例汇总，也无平台侧 `eval_judge` 费用确认与自动打分接口。
2. **在线试聊无流式 SSE、无多轮历史、切换 `adapter` 静默失效（`REQ-EVAL-102`）**：
   - `templates/project/serve/app.py.tpl:74-79,185-218` 的 `ChatRequest` 不支持 `stream: bool`，只能阻塞返回整段 JSON。
   - `src/ftflow/api/routes_playground.py:249-254` 在已有 `active` 试聊服务时直接返回 `200` 旧服务，**完全忽略 `req.adapter` 变化**；`PlaygroundCompareRequest`（`routes_playground.py:51-57`）只接收单轮 `prompt`/`system`，无独立双路 `messages[]` 历史、无 SSE 流式对比接口、无测试集抽题接口、无 OpenAI 兼容接入片段，且 R6 冲突（`409`/`17`）未透出 `blocking_job`。
3. **模型导出无 Web API/后台任务、硬编码 ChatML 模板、缺 `llama.cpp` 按需确认安装且保留大体积中间文件（`REQ-EXP-101`、`REQ-EXP-102`、`OQ-01`）**：
   - `src/ftflow/core/model_export.py` 仅被 CLI 调用，无 REST API、后台运行入口 `runtime/model_export_cli.py` 与流式下载；若后台 `service.start_detached` 直接调用 `export_model()`（`model_export.py:691-730`）会触发**双重加锁（码 17）与双 JobStore 记录**。
   - `model_export.py:146` 的 `resolve_adapter` 只检查 `is_dir()`，未校验 `adapter_config.json` 与符号链接逃逸；`_export_lock_names`（`model_export.py:458-464`）缺少 `platform.system() != "Darwin"` 对齐（对比 `routes_playground.py:144-149`、`runner.py:213-219`）。
   - `render_ollama_modelfile`（`model_export.py:210-236`）硬编码 `<|im_start|>`/`<|im_end|>` ChatML，`_build_plan`（`model_export.py:348-350`）默认 `"qwen"`，导致 DeepSeek/Llama-3/Gemma-2/GLM-4 导出乱码。
   - `_run_export_pipeline`（`model_export.py:622-637`）在 `q4_k_m`/`q8_0` 量化完成后保留巨大的 `model-f16.gguf` 中间文件。
   - `src/ftflow/core/llama_cpp.py` 尚未建立；且 **2026-12-26 实测**：本 VM 访问 `https://api.github.com/repos/ggml-org/llama.cpp/releases/latest` 返回 HTTP `403`，无法在会话内拉取官方真实 SHA-256 校验值。
4. **开发者模式缺独立工程验收/骨架 ZIP 下载/Sweep 只读视图，且第 5 步仍为占位卡片（`REQ-EXP-103`）**：
   - `core/verify.py`、`core/export.py`、`core/sweep.py` 无 HTTP 接口；其中 `sweep.load_summary`（`sweep.py:431-435`）缺少 `key` 合法性正则与 `assert_no_symlink_chain` 守卫。
   - `web/src/App.tsx:1631-1662` 的 `renderExportStepCard` 仍显示「M1-E 开放」占位文案，且 `web/scripts/check_m1b_onboarding.mjs:377` 锁定了 `"M1-E"` 字符串；`web/scripts/check_m1d_monitoring.mjs:623` 依赖 `function renderExportStepCard(` 锚点。

## 决策

```mermaid
flowchart TD
    subgraph Web["Web 控制面 (web/src/)"]
        ECP["EvalComparePanel.tsx"]
        PGP["PlaygroundPanel.tsx + TurnView / Snippets"]
        EXP["ExportDeployPanel.tsx + LlamaCppConfirmModal.tsx"]
        DEV["DevExportCard.tsx"]
        API["lib/api.ts + lib/m1e_helpers.ts"]
    end
    subgraph APIPy["FastAPI 层 (src/ftflow/api/)"]
        PRJ["routes_projects.py (adapters / eval / eval/judge)"]
        PLY["routes_playground.py (start 409 mismatch / compare/stream / test-sample)"]
        DAT["routes_data.py (GET /reports 增强)"]
        EXPAPI["routes_export.py (llama-cpp / model/exports / verify / archive / sweeps)"]
    end
    subgraph Runtime["执行面 (src/ftflow/runtime/ & templates/)"]
        MCLI["runtime/model_export_cli.py"]
        EVALT["templates/project/eval.py.tpl"]
        SERVET["templates/project/serve/app.py.tpl"]
    end
    subgraph Core["领域核心 (src/ftflow/core/)"]
        EVR["eval_report.py (summary + judge)"]
        LCP["llama_cpp.py (manifest + SHA-256 fail-closed)"]
        MEXP["model_export.py (5-family + held_lock + cleanup)"]
        VSW["verify.py / export.py / sweep.py / jobs.py"]
    end

    ECP --> PRJ & DAT & API
    PGP --> PLY & API
    EXP --> EXPAPI & API
    DEV --> EXPAPI & API
    PRJ --> EVR & VSW
    PLY -. "HTTP SSE" .-> SERVET
    PRJ -. "start_detached" .-> EVALT
    EXPAPI --> LCP & MEXP & VSW
    EXPAPI -. "start_detached" .-> MCLI
    MCLI --> MEXP
```

*图 1：M1-E 评测对比、流式双路试聊、模型导出与开发者验收分层架构（触发：`REQ-EVAL-101~102`、`REQ-EXP-101~103` / `ADR-0028`；严守 `scripts/fitness_check.sh` 零反向依赖与零引擎字面量）*

```mermaid
sequenceDiagram
    participant UI as "ExportDeployPanel (Web)"
    participant API as "routes_export.py"
    participant SVC as "service.start_detached"
    participant WRK as "supervisor/worker.py"
    participant CLI as "runtime/model_export_cli.py"
    participant CORE as "core/model_export.py"

    UI->>API: "POST /model/exports (Idempotency-Key)"
    API->>CORE: "预校验格式/量化/adapter_config/git忽略"
    API->>SVC: "start_detached(kind='model.export', argv)"
    SVC->>WRK: "跳过 prepare_run()/exp-NNN（run_dir=None），唯一一次持锁并建 running Job"
    SVC-->>API: "202 Accepted (job.id)"
    WRK->>CLI: "python -m ftflow.runtime.model_export_cli"
    CLI->>CORE: "run_export_with_held_lock(root, name, job_id, opts)"
    CORE->>CORE: "5族模板匹配 -> 合并 -> GGUF量化 -> 清理model-f16.gguf -> 写manifest（日志直写 stdout）"
    CLI-->>WRK: "退出码 0 / 非重试码（EXIT_RUNTIME 映射为 EXIT_EXPORT=8）"
    WRK->>WRK: "跳过 OOM _heal_plan() 与自动重启，唯一一次 jobs.mark_finished"
```

*图 2：`model.export` 后台导出单锁单任务时序（杜绝双重加锁码 17、双 Job 记录、双写日志、误重试与孤儿 `exp-NNN`）*

### 决策 1（A1，已拍板）：仅解冻两份模板，严守 G1–G6 与零新依赖

- **解冻白名单**：仅修改 `templates/project/eval.py.tpl` 与 `templates/project/serve/app.py.tpl`；其余模板、`pyproject.toml`、`uv.lock`、`web/package.json`、`web/pnpm-lock.yaml`、`spec.py`、`project_schema.json`、`tutorial/raw.jsonl` 保持与 `ac6a64e` 零差异。
- **`templates/project/eval.py.tpl`**：
  - 将 `MAX_NEW_TOKENS` 由 `48` 提升至 `256`，新增 CLI 参数 `--max-new-tokens`（校验 `16 <= value <= 2048`，非法退 `EXIT_CONFIG = 2`）。
  - 新增 `split_conversation(row) -> tuple[list[dict[str, str]], str, str]`：锚定**最后一条非空 `assistant` 消息索引**为 `gold`，取 `messages[:last_assistant_idx]` 作为 `prompt_messages`，并在 `prompt_messages` 内取最后一个 `user` 作为 `last_user`（正确处理尾部悬空 `user`、连续 `user` 轮次与对话中途 `system` 消息；无 `assistant` 或其前无 `user` 则跳过）；同时保留 `split_messages(row)` 旧签名兼容既有调用方。
  - 报告 JSON 记录 `max_new_tokens` 及每条样本的 `turns`（对话轮数；`eval.py.tpl:320` 维持 `prompt`/`gold`/`answer`/`f1` + `turns`，无逐样本 `loss`）。直接执行 CLI `eval.py` 不能 `import ftflow`（G1），故 CLI 内仅做 `resolve().is_relative_to(ROOT.resolve())` 越界检查，而平台 API 侧强制执行 `paths.assert_no_symlink_chain`。继续全相对路径（G3）、零新增 pip 依赖（G4）。
- **`templates/project/serve/app.py.tpl`**：
  - `ChatRequest` 新增 `stream: bool = False`；`chat_completions` 返回类型标注（`:186`）由 `-> dict[str, Any]` 改为 `-> Any`，避免 FastAPI 在返回 `StreamingResponse` 时触发响应校验报错；默认 `stream=False` 的 JSON 响应结构逐字段保持不变（兼容 `tests/test_eval.py:311` 与 `tests/test_api_onboarding.py:426`）。
  - `stream=True` 时使用已装依赖 `transformers.TextIteratorStreamer` 与标准库 `threading`（函数内惰性导入 `TextIteratorStreamer`，避免轻量测试桩缺属性崩启动），返回 `StreamingResponse(..., media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})`。
  - **防竞态与防挂死**：在启动生成线程**之前**调用 `INFER_LOCK.acquire()`，在线程体 `try ... finally:` 内释放（若 `thread.start()` 本身抛异常则在外层 `except BaseException:` 立即释放）；向 `TextIteratorStreamer` 显式传入具名超时常量 `timeout=STREAM_TOKEN_TIMEOUT_SECONDS`（`60.0`），捕获 `queue.Empty` 后输出 `data: {"error":{"message":...}}\n\n` + `data: [DONE]\n\n` 并收流。开始/逐块/结束均调用 `touch_activity()` 防止空闲看门狗误杀活跃流；正常流输出 OpenAI 兼容 `data: {"object":"chat.completion.chunk",...}\n\n` 与终态 `data: [DONE]\n\n`。

### 决策 2（A2，已拍板）：评测报告解读、平台侧 LLM Judge 与顺序双路流式试聊（`REQ-EVAL-101~102`）

- **评测适配器列表与参数**：
  - `core/runner.py` 新增 `list_adapters(project_dir)`（枚举 `artifacts/adapters/exp-NNN`，按编号降序，验证 `adapter_config.json` 为普通文件且经 `paths.assert_no_symlink_chain` 校验无软链逃逸）；`describe_eval(project_dir, adapter="", *, max_new_tokens=None)` 仅在 `max_new_tokens is not None` 时追加 `--max-new-tokens`（保持 `tests/test_eval.py:36,53,69` 兼容）。
  - 新增 `GET /api/projects/{name}/adapters`；`EvalRequest` 新增 `max_new_tokens: int = Field(default=256, ge=16, le=2048)`；`start_eval`（`routes_projects.py:1019-1027`）在显式指定 `adapter` 时执行 `assert_no_symlink_chain` 与 `adapter_config.json` 校验。
- **中文汇总与平台侧 LLM Judge（`src/ftflow/core/eval_report.py`）**：
  - `build_evaluation_summary(evaluation)` 返回指标中文解释与优劣方向（`loss`/`ppl` 越低越好、`char_f1` 越高越好）、综合中文结论（含样本数 `< 30` 置信度提醒）、进步最明显与退步典型样例对（**仅按逐样本 `char_f1` 差值排序**，因 `eval.py.tpl:320` 不记录逐样本 `loss`）。
  - `GET /api/projects/{name}/reports`（`routes_data.py:668-675` → `data_workbench.read_workbench_reports`）保留原有 7 个键，增量返回 `evaluation_summary` 与 `evaluation_judge`（缺失为 `None`，读前经 `assert_no_symlink_chain`）。
  - `POST /api/projects/{name}/eval/judge`：`EvalJudgeRequest(confirm: bool = False, max_samples: int = Field(default=20, ge=1, le=50), blind: bool = True, dry_run: bool = False)`（同步调用上限 `max_samples <= 50`，具名超时 `JUDGE_PER_SAMPLE_TIMEOUT_S = 30.0`、`JUDGE_TOTAL_TIMEOUT_S = 180.0`）。
    - `dry_run=True` **免要求 `Idempotency-Key`**（对齐 `distill_plan`，`routes_projects.py:1103`），调用 `plan_eval_judge` 零联网预估样本数与 token 消耗、返回 `configured`/`has_api_key`/`requires_confirm=True`。
    - **精确错误码（映射见 `api/common.py:117-125`）**：缺 `reports/evaluation.json` 或 `finetuned.samples` 退 `EXIT_CONFIG=2`（`422`）；`eval_judge` 槽位 `base_url` 或 `model` 未配置退 `EXIT_PREFLIGHT=10`（`422`）；`dry_run=False` 且 `confirm=False` 退 `EXIT_APPROVAL=6`（`409`）。
    - `dry_run=False` 需 `Idempotency-Key`（作用域 `f"eval_judge:{name}"`，登记入 `jobs._EXACT_PROJECT_SCOPE_PREFIXES`），并在确认执行后通过 `lifecycle.append_project_audit(root, name, ...)`（对齐 `data_workbench.py:368`）记录 R4 审计事件（含操作、样本上限、已评/失败数、provider/model，零密钥）。
    - **确定性部分失败语义**：单条样本网络/超时/解析失败时记录该条 `{"status": "error", "error": scrubbed_reason}` 并累加 `failed_count` 后继续；触及 `JUDGE_TOTAL_TIMEOUT_S` 总墙钟预算时提前停止。批次结束后原子写入 `reports/evaluation_judge.json`（含 `status: "succeeded" | "partial" | "failed"`、`judged_count`、`failed_count`、`stopped_reason`）；`judged_count > 0` 返回 `200`，`judged_count == 0` 在落盘失败摘要后返回 `502` Problem Details。
    - **凭据隔离、重定向与防注入**：仅在控制面内存调用 `settings.resolve_slot(root, "eval_judge")`（兼容 OpenAI `/chat/completions` 与 Anthropic `/v1/messages`，经 `settings.validate_url` 校验）；`httpx` 显式设 `follow_redirects=False` 防止 `Authorization`/`x-api-key` 随重定向泄露；允许空 `api_key`（省略鉴权头，对齐 `settings.py:564,574` 支持本机 Ollama/vLLM 裁判）。Judge prompt 将不可信候选回答置于 `<candidate_a>...</candidate_a>` / `<candidate_b>...</candidate_b>` 数据边界内并声明仅作数据评审（防提示词注入）；严格校验 JSON 输出（`winner` ∈ `{"A", "B", "tie"}`）不崩溃不泄密。API Key **绝不**传入任何子进程 env、命令凭证、日志、审计记录、`idempotency` 表或 `reports/evaluation_judge.json`；错误信息及写入前载荷均经 `settings.scrub_secrets(text, (api_key,))` 全量脱敏；`jobs.idempotency_bind` 仅写入紧凑结果引用（`EVAL_JUDGE_REL_PATH` + `status`/`judged_count`/`failed_count`），绝不存完整样本正文。
    - `blind=True` 时随机互换基座/微调为 A/B 顺序送评，落盘前映射回 `base`/`finetuned`/`tie` 消除位置偏好。
- **流式双路多轮试聊（`src/ftflow/api/routes_playground.py`）**：
  - **统一 `playground_start` 规则（R1 安全）**：`active is not None` 时，**空 `req.adapter`（`""` 或纯空白）直接复用当前在跑试聊服务（`200`）**；非空 `req.adapter` 解析后若与在跑服务 `adapter_path`（优先读 `/health`，回退解析 `argv`/`command`）一致则回 `200` 复用，**若解析为不同 adapter 则返回 `409` Problem Details（附 `current_adapter`/`requested_adapter`/`hint`），绝不静默强杀在跑试聊进程**；前端据此提供显式「停止并切换版本」动作。
  - **跨工程 R6 冲突 `blocking_job`**：`runner.reject_concurrent` 抛 `EXIT_CONCURRENT=17` 时先查 `jobs.running_job(root, name)`；`locks.acquire` 抛 `EXIT_CONCURRENT=17` 时跨工作区查 `jobs.active_jobs(root)`（`core/jobs.py:481`，涵盖 `running`/`lost`；若锁被外部 CLI 进程持有且库内无活跃任务则置 `blocking_job: None`），在 `409` 响应体附加 `blocking_job: {id, kind, status, project}`（或 `None`），前端直达对应任务日志或提示停止。
  - **多轮独立历史与顺序双路 SSE**：`PlaygroundCompareRequest.prompt` 放宽为 `Field(default="", max_length=MAX_COMPARE_PROMPT_CHARS)`（现 `:54` 为 `min_length=1`），并在服务端统一校验 `prompt` / `messages` / `base_messages` / `finetuned_messages` 至少有一项非空（否则 `422`）；新增 `POST /api/projects/{name}/playground/compare/stream` **在创建 `StreamingResponse` 之前**完成全部参数校验、在跑服务检查与 `/health` 探测，失败时返回 Problem Details JSON（`409`/`422`/`503`），就绪后**严格串行**先推 `base` 路再推 `finetuned` 路（两路 `assistant` 历史完全隔离绝不串味，`<=64` 条、单条 `<=8192` 字符；若命中旧版非流式 `serve/app.py` 返回 `application/json`，自动降级为单块 `delta` + `lane_done`）。SSE 事件集：`meta`、`lane_start`、`delta`、`lane_done`、`lane_error`、`done`。
  - **盲测 A/B 与接入片段**：盲测洗牌、揭示与人工投票状态留在前端 `PlaygroundPanel`（导出 JSON 记录时包含投票与揭示信息，默认不泄露标签）；`GET /playground/status` 在 `ready` 时透出 `endpoint_url`、`curl_snippet`、`python_snippet`（回环 `http://127.0.0.1:<port>/v1/chat/completions`，零凭据）；新增 `GET /api/projects/{name}/playground/test-sample`（经 `assert_no_symlink_chain` 从 `datasets/validated/test.jsonl` 随机抽题）。

### 决策 3（A3 / `OQ-01`，已拍板）：五系列模板、后台导出单锁单任务、中间 `model-f16.gguf` 自动清理与诚实 Fail-Closed `llama.cpp` 清单（`REQ-EXP-101~102`）

- **后台单锁单任务、单写日志、禁误重试/误自愈与零孤儿 `exp-NNN`**：
  - 新增 `src/ftflow/runtime/model_export_cli.py`（参照 `runtime/distill_cli.py`），调用 `model_export.run_export_with_held_lock(root, name, job_id, options)`，**绝不二次调用 `locks.acquire`、`runner.reject_concurrent`、`jobs.create_job` 或 `jobs.mark_finished`**（全部由 `service.start_detached` + `supervisor/worker.py` 唯一接管）。
  - **单写日志（消除双写竞争）**：`worker.py:720` 以 `"w"` 模式打开 `job.log_path` 并接管子进程 stdout/stderr；而 `model_export._run_step`（`:496`）以 `"a"` 模式直开同一 `log_path`。在 `run_export_with_held_lock` 中改为将步骤命令与子进程输出直写 `sys.stdout`（由 `worker.py` 作为 `job.log_path` 的**唯一写入者**）；仅前台 CLI `export_model()` 保留 `"a"` 模式。
  - **禁止不安全重试与 OOM 自愈**：`worker.py:32` 将 `INTERNAL_EXIT`（即 `EXIT_RUNTIME=9`，`core/errors.py:14,26`）列入 `RETRYABLE_EXITS`，`worker.py:652-689` 重试码 `9` 会再次撞上 `_validate_destination`（`model_export.py:268-275`）并因半成品非空目录覆盖真实报错为 `EXIT_EXPORT=8`。双保险修复：① `model_export_cli.py` 保留非重试 `FtwError.code`，并将 `EXIT_RUNTIME` 及未预期异常收敛为非重试 `EXIT_EXPORT=8`；② `supervisor/worker.py` 对 `job.kind == "model.export"` 跳过自动重启；③ `worker.py:630,660` 将 `_heal_plan()` 严格限定为 `job.kind.startswith("train.")`。
  - **零孤儿 `exp-NNN`（选定唯一极简方案）**：`service.start_detached`（`service.py:225`）默认调 `runner.prepare_run()` → `allocate_run_dir()`（`runner.py:408,657`），会白白消耗 `experiments/exp-NNN` 并写出指向不存在 `adapter_dir` 的 `summary.json`。选定在 `service.start_detached` 中对 `kind == model_export.KIND_MODEL_EXPORT` **跳过 `runner.prepare_run()`、`runner.write_credentials()` 与 `runner.write_run_state()`**，以 `argv=base_argv, run_dir=None` 调 `jobs.create_job(...)`（`jobs.py:388` 已支持 `None`；`worker.py:628,647,696,726,753,773` 与 `service.terminal_refs:148` 均已兼容 `run_dir=None`），真实 `cmd.json` 与 `export_manifest.json` 仍由 `model_export._write_export_inputs` 落盘于 `artifacts/exports/<adapter>-<fmt>[-<quant>]`。
  - `model_export.resolve_adapter` 强制校验 `assert_no_symlink_chain` 与 `(resolved / "adapter_config.json").is_file()`；`_export_lock_names` 对齐 `routes_playground.py:144-149` 与 `runner.py:213-219`，在 Darwin MPS 下不误占训练机 GPU 锁；`runner.lock_resources`（`runner.py:193-220`）中将 Darwin MPS 跳过 GPU 锁的规则**严格收窄到 `model.export`**，保持 `is_gpu_kind` 与 `train.*`/`eval.*`/`export.*`/容器任务锁行为不变。
  - **目录命名防碰撞（`model_export.py:338`）**：将默认导出目录由 `f"{adapter_id}-{fmt}"` 改为：`gguf`/`ollama` 使用 `f"{adapter_id}-{fmt}-{quant}"`（防止 `q4_k_m` 与 `q8_0` 撞车），`merged` 维持 `f"{adapter_id}-merged"`（兼容 `tests/test_model_export.py:161`）。
  - **monkeypatch 兼容**：`_find_llama_cpp_tool` → `llama_cpp.find_tool(tool_name, *, root=None, which=None)` 保留可注入 `which` 参数（默认传 `model_export.shutil.which`），保证 `tests/test_model_export.py:292,:355` 对 `model_export.shutil.which` 的 monkeypatch 继续生效。
- **五系列对话模板自动匹配与优先级（Modelfile + 合并配方同源）**：
  - **模板优先级**：显式 `project.training.backend_options.get("template")` > `match_export_template(project.model.id)` > `"qwen"`（兜底并写警告）。
  - 在 `core/model_export.py` 定义覆盖 `selector.MODEL_CATALOG` 全部五系列的 `EXPORT_TEMPLATES` 与 `match_export_template(model_id)`；**匹配顺序必须先判 `deepseek` 再判 `qwen`**，避免 `deepseek-ai/DeepSeek-R1-Distill-Qwen-*` 被误判为普通 `qwen`：
    - `DeepSeek-R1` / `DeepSeek`：`recipe_template = "deepseekr1" | "deepseek"`，Modelfile 使用 `<｜begin▁of▁sentence｜>` / `<｜User｜>` / `<｜Assistant｜>` / `<｜end▁of▁sentence｜>` 与 stop `<｜end▁of▁sentence｜>`。
    - `Llama-3`（含 `3.1`/`3.2`）：`recipe_template = "llama3"`，Modelfile 使用 `<|begin_of_text|>` / `<|start_header_id|>...<|end_header_id|>` / `<|eot_id|>` 与 stop `<|eot_id|>`, `<|end_of_text|>`。
    - `Gemma-2` / `Gemma`：`recipe_template = "gemma"`，Modelfile 使用 `<start_of_turn>user` / `<end_of_turn>` / `<start_of_turn>model`（将 `.System` 并入首条用户消息）与 stop `<end_of_turn>`。
    - `GLM-4`：`recipe_template = "glm4"`，Modelfile 使用 `[gMASK]<sop><|system|>` / `<|user|>` / `<|assistant|>` 与 stop `<|user|>`, `<|observation|>`, `<|endoftext|>`。
    - `Qwen`（含 `2.5`/`3`）及未知兜底：`recipe_template = "qwen"`，ChatML（`<|im_start|>`/`<|im_end|>`）；未知架构显式写入警告。
  - `model_export.py:633` 处向 `render_ollama_modelfile(...)` 同时传入 `model_id=plan.project.model.id` 与解析后的 `template_name=plan.template`；未传 `model_id`/`template_name` 时仍默认 ChatML 以保持向后兼容（保护 `tests/test_model_export.py:219`）。
- **自动清理 `model-f16.gguf` 与准确 `export_manifest.json`**：
  - 当 `fmt in ("gguf", "ollama")` 且 `quant in ("q4_k_m", "q8_0")` 时，量化子进程退出码 `0` 且 `model-<quant>.gguf` 存在且大小 `> 0` 后，自动 `unlink` 中间文件 `model-f16.gguf`，并在 manifest 记入 `"cleaned_intermediate": ["model-f16.gguf"]`。
  - `_collect_manifest_files(plan.destination)` **必须在清理之后执行**，确保 `export_manifest.json["files"]` 仅包含真实保留的文件及其准确 SHA-256，绝不留过期哈希或缺失条目。`quant == "f16"` 时保留 `model-f16.gguf` 不删。
- **`src/ftflow/core/llama_cpp.py` 固定清单、安全解包与诚实 Fail-Closed（`OQ-01`）**：
  - 缓存路径：`<workspace>/cache/tools/llama.cpp/<tag>/<platform_key>/`（平台级共享缓存，不污染 `projects/`）；写入与原子 `os.replace` 前校验 `tag`/`platform_key` 正则（`^[A-Za-z0-9._-]+$`，拒 `..`/`/`）及 `assert_no_symlink_chain`。
  - **诚实规则（2026-12-26 实测记录）**：本 VM 请求 `https://api.github.com/repos/ggml-org/llama.cpp/releases/latest` 返回 HTTP `403`，无法核验官方发布包 SHA-256。因此 `RELEASE_MANIFEST` 中 `sha256` 与 `convert_script_sha256` **显式留空（`""`）且 `verified=False`**，严禁编造任何假 SHA-256 哈希；`install_llama_cpp` 遇到未校验或非 64 位小写 hex 摘要时**Fail-Closed 拒绝下载（退 `EXIT_PREFLIGHT=10`，HTTP `422`）**，明确提示配置离线 `FTFLOW_LLAMA_CPP_DIR` 或在清单中填入经官方核验的 SHA-256 摘要（待最终同步时记入 `AGENTS.md §1.3`）。
  - **HTTP 状态映射（以 `api/common.py:117-132` 为唯一事实源）**：`EXIT_PREFLIGHT=10` → **`422`**，`EXIT_APPROVAL=6`（`confirm=False`）→ **`409`**，`EXIT_CONFIG=2` → **`422`**，`EXIT_EXPORT=8` → **`409`**，`EXIT_CONCURRENT=17` → **`409`**。
  - **下载与解包安全校验**：
    - `confirm=True` 门禁（否则退 `6` / `409`）；`httpx` 设 `follow_redirects=False` 并做手工逐跳重定向校验（最多 `5` 跳，每一跳均强制 `https://`、主机白名单 `github.com` / `raw.githubusercontent.com` / `objects.githubusercontent.com`、禁 userinfo/fragment）。
    - **双资产一致校验**：对预编译压缩包与 `convert_hf_to_gguf.py` **均**执行相同的 HTTPS 白名单、逐跳重定向校验、体积上限（压缩包 `256 MiB`、脚本单独上限如 `16 MiB`）、流式 SHA-256 核验与**不匹配立即 `unlink` 临时文件**。
    - **ZIP 校验**：检查 `stat.S_ISLNK(info.external_attr >> 16)` 并拒绝非普通文件/非目录类型，拦截绝对路径、`..`、`\`、`\x00`、盘符前缀（如 `C:`），剥离 setuid/setgid 位，**仅对 `llama-quantize`** 设置可执行权限。
    - **Tar 校验**：拒绝 `issym()`、`islnk()`、`isdev()`、`ischr()`、`isblk()`、`isfifo()`，拦截绝对路径、`..`、`\`、`\x00`、盘符前缀。
    - **体积与依赖探测**：同时强制**单文件上限**（`MAX_ENTRY_BYTES = 256 MiB`）与**解压累计实读字节上限**（`512 MiB`）及成员数 `<= 1000`；以 `importlib.util.find_spec("gguf")` 无副作用探测 `gguf` 依赖（不直接 `import gguf`，也不静默 `pip install`）。持有叶子 `flock("llama-cpp-install")` 防并发下载。
- **导出 REST 路由（`src/ftflow/api/routes_export.py`）与幂等作用域（`core/jobs.py`）**：
  - `GET /api/llama-cpp/status`（只读）、`POST /api/llama-cpp/install`（`confirm=true`，全局作用域 `"llama_cpp:install"` — **严禁**放入 `jobs._EXACT_PROJECT_SCOPE_PREFIXES`，避免删除任意工程误清全局幂等键）。
  - `POST /api/projects/{name}/model/exports`（`dry_run=true` **免要求 `Idempotency-Key`** 并返 `200` 预览，对齐 `distill_plan`；真实导出走作用域 `f"model_export:{name}"` — **放入** `_EXACT_PROJECT_SCOPE_PREFIXES`，仅允许服务端计算 `artifacts/exports/<adapter>-<fmt>[-<quant>]` 相对路径，拒客户端绝对路径，返 `202`）。
  - `GET /api/projects/{name}/model/exports`（枚举清单 + `git_ignored` + `ollama_command` + 本地绝对路径提示）与 `GET /api/projects/{name}/model/exports/{export_id}/files/{filename:path}`（**显式排除包含绝对 `output_dir` 与 `argv_steps` 的 `cmd.json`（`model_export.py:565-567`）**，仅放行 `export_manifest.json` 登记文件（剔除 `cmd.json`）、`export_manifest.json` 与 `Modelfile`；先校验 `export_id` 合法性与每段 `assert_no_symlink_chain` 再 `.resolve()`；流式分块 `1 MiB` 下载，禁全量读入内存，`Cache-Control: no-store`、`X-Content-Type-Options: nosniff`、清洗后 `Content-Disposition: attachment`）。

### 决策 4（A4，已拍板）：开发者模式独立工程验收、骨架 ZIP 与 Sweep 只读视图（`REQ-EXP-103`）

- **`POST /api/projects/{name}/verify`**：支持 `standalone: bool = False`。`standalone=True` 调用完整 `verify.verify_project(proj_dir)`（含 G5 `verify.py:661` `copytree` 临时副本执行 `build_data.py`，超时 `120s`，明确记录信任边界为 `core/verify.py:7-10` 仅限用户自生成工程）；`standalone=False` 执行 `SPEC`/`G1`/`G2`/`G3`/`G4`/`G6` 与语法/数据源路径静态检查（跳过子进程）。返回分组后的 `checks`、`errors`、`notes` 及等价 `cli`。
- **`GET /api/projects/{name}/export/archive`**：基于 `export.is_excluded(rel)`（`core/export.py:62-71`）并**额外排除 `.env.*`、`*.pem`、`*.key`、`secrets.json`** 流式打包工程代码骨架 ZIP；使用 `os.walk(proj_dir, followlinks=False)` 在遍历入口**提前剪枝被排除目录**（避免进入大体积 `datasets/`/`artifacts/`/`.git/` 与任何软链），单文件及父目录均经 `assert_no_symlink_chain` 复核；写入磁盘缓冲 `tempfile.TemporaryFile()` 后以 `64 KiB` 分块流式返回（`<= 256 MiB` 未压缩上限 / `<= 5000` 文件上限），并在**构建失败路径与客户端断连 `finally:` 路径**均显式关闭临时文件句柄；设 `Content-Disposition: attachment; filename="<name>-project.zip"`、`X-Content-Type-Options: nosniff` 与 `Cache-Control: no-store`。
- **`GET /api/projects/{name}/sweeps` 与 `GET /api/projects/{name}/sweeps/{key}`**：严格只读；在 `core/sweep.py` 新增 `key` 正则校验（`^[0-9a-f]{8}$`，拒穿越）与 `assert_no_symlink_chain`，列出每组 `sweep.json` 摘要、详情 `report.md` 与等价 `cli`。
- **前端组件与既有锚点保全**：
  - 零 `import` 纯逻辑模块 `web/src/lib/m1e_helpers.ts`（符合 Node 22 原生可擦除 TS 语法）；`web/src/lib/api.ts` 内的 `getJson`、`postJson`、`isSafeDownloadFilename`、`parseContentDispositionFilename` 均为模块私有辅助，直接在 `api.ts` 内部复用。
  - 新增兄弟组件 `EvalComparePanel.tsx`（挂入 `DataReports.tsx` `view="eval"`，保留 `DataReports.tsx:148` 文案不变）、`PlaygroundTurnView.tsx` 与 `PlaygroundSnippets.tsx`（`PlaygroundPanel.tsx` 原位增强，**逐字保留 `check_m1a_fixes.mjs:111-175` 全部切片锚点**）、`ExportDeployPanel.tsx`、`LlamaCppConfirmModal.tsx`、`DevExportCard.tsx`。
  - **`App.tsx`**：保留 `function renderExportStepCard(` 签名（保护 `check_m1d_monitoring.mjs:623`），将内部占位替换为 `<ExportDeployPanel>`；在开发者模式与简洁模式 `<details className="card dev-tools">` 内挂载 `<DevExportCard>`。
  - 更新 `web/scripts/check_m1b_onboarding.mjs:377` 过时的 `"M1-E"` 占位断言为真实 `<ExportDeployPanel` 挂载断言；新增 `web/scripts/check_m1e_eval_export.mjs` 校验全部 M1-E 纯函数与静态安全约束（零 `#hex`/`rgba?(` in `.tsx`、零裸 `✓`/`✗` in `App.tsx`、零 `any`、零 `window.confirm`、零裸 `<a href>` 下载、保留 M1-A~D 全部检查脚本全绿）。

## 被否方案

- **编造 `llama.cpp` 预编译包 SHA-256 摘要或关闭校验直接下载**：直接违反 ADR-0023 禁隐式未校验下载与诚实准则；改为结构化空摘要 + `verified=False` fail-closed，配合 `FTFLOW_LLAMA_CPP_DIR` 离线回退。
- **后台导出线程直接调 `model_export.export_model()`**：会二次抢工程/GPU 锁（自死锁/码 17）、双写 `job.log_path` 并创建第二条 `JobStore` 记录；改为 `runtime/model_export_cli.py` + `run_export_with_held_lock()`（日志走 `sys.stdout`，`worker.py` 单写）。
- **让 `model.export` 走 `runner.prepare_run()` 分配 `exp-NNN`**：会浪费训练实验编号并产出指向不存在 `adapter_dir` 的 `summary.json`；改为 `service.start_detached` 对 `model.export` 传入 `run_dir=None`。
- **允许 `worker.py` 对 `model.export` 执行退出码 9 重试或 OOM `_heal_plan()`**：导出目录非空不可变，重试只会掩盖真实报错为码 8，自愈只适用 `train.*`；改为 `model_export_cli.py` 收敛码 8 + `worker.py` 禁重试且 `_heal_plan()` 限 `train.*`。
- **通过 HTTP 下载路由暴露 `cmd.json`**：`cmd.json` 含宿主绝对路径 `output_dir` 与完整 `argv_steps`；改为单文件下载白名单显式排除 `cmd.json`。
- **量化后保留 `model-f16.gguf`**：导致 7B 模型导出目录白白膨胀数倍磁盘占用；改为 `q4_k_m`/`q8_0` 成功后自动清理并随后重算 `export_manifest.json`。
- **将 `llama_cpp:install` 放入 `jobs._EXACT_PROJECT_SCOPE_PREFIXES`**：会使删除任意工程误清工作区全局工具安装幂等键；保持全局独立作用域。
- **切换试聊 `adapter` 时静默强杀在跑试聊进程**：违反 `AGENTS.md §2.6 R1`；改为非空不同版本返回 `409` 详情（空 `req.adapter` 仍复用 `200`）并由 UI 引导用户显式点击「停止并切换版本」。
- **并行向同一本地推理服务同时发 `base` 与 `finetuned` 请求**：`serve/app.py` 单模型持 `INFER_LOCK`，并发不仅无提速还易触发超时/抖动；改为顺序双路 SSE 流式推送。
- **将 API Key 传给 `eval.py` 子进程跑 LLM Judge**：扩大密钥泄露面并破坏 G1–G6 独立性；改为平台控制面内存调 `settings.resolve_slot("eval_judge")`。
- **全量把导出权重或工程 ZIP 读入内存返回**：触发 OOM（违背 PRD `NFR-04`）；改为分块文件流与磁盘缓冲 `TemporaryFile` 流式传输。

## 后果与回滚

- **正面后果**：打通 M1 完整小白闭环——评测支持 256 token 与多轮上下文、中文结论及受控同步 LLM Judge（`<= 50` 样本、有界超时、审计与脱敏）；在线试聊支持版本切换提示、多轮独立历史双路流式 SSE、盲测 A/B 投票、测试集抽题与接入代码复制；模型导出支持五系列正确对话模板、后台单锁单任务单写日志、零孤儿 `exp-NNN`、防碰撞 `-{quant}` 目录命名、自动清理 `model-f16.gguf`、准确 manifest、剔除 `cmd.json` 的流式单文件下载与诚实 fail-closed `llama.cpp` 按需安装框架；开发者模式补齐 G1–G6 验收、不含敏感/大文件的骨架 ZIP 下载与只读 Sweep 对比。
- **兼容性影响**：冻结文件零改动；`eval.py.tpl` 默认值 `48 → 256`、`serve/app.py.tpl` 默认 `stream=False` JSON 响应与 `describe_eval` 无 `max_new_tokens` 时的 argv 均保持向后兼容；`render_ollama_modelfile` 无 `model_id`/`template_name` 时维持 ChatML 默认；`model_export` 的 `merged` 导出目录维持 `{adapter}-merged` 且 `which` 可注入兼容 `test_model_export.py:161,219,292,355`；`runner.lock_resources` 仅收窄 `model.export` 在 Darwin MPS 下的锁口径；`GET /reports` 原有 7 个键完整保留；`check_m1b_onboarding.mjs:377` 从占位字符串断言更新为真实组件挂载断言；`check_m1a_fixes.mjs` 与 `check_m1d_monitoring.mjs` 全部锚点完好。
- **风险与遗留**：在当前无外网 GitHub API 权限（HTTP `403`）的 VM 上，`llama.cpp` 在线下载分支保持 fail-closed，待可访问官方发布页环境核验填入真实 SHA-256 后启用（在最终一次性 `AGENTS.md` 同步时记入 `§1.3`，严守 `<= 400 行 / < 32,768 字节`）。
- **回滚**：按 Tasks 1–6 分批独立提交，任一任务可独立 `git revert`；无破坏性 DB schema 变更（仅在 `jobs.py` 扩展幂等前缀列表）。

## 验收判据（GWT）

1. **`REQ-EVAL-101`**：Given 工程存在有效 `exp-001` 与多轮 `test.jsonl`（含 `system`、连续 `user`、尾部悬空 `user` 与长回答），When 调用 `GET /adapters`、`POST /eval`（`max_new_tokens=256`）、`GET /reports` 及 `POST /eval/judge`（先免幂等键 `dry_run=true`，再未确认 `confirm=false`，最后 `confirm=true` 且 `max_samples <= 50`），Then `eval.py.tpl` 锚定末条 `assistant` 保留多轮/system 且不截断于 48 token（G1–G6 仍过）；非法 `adapter` 或软链逃逸被拒；`reports` 含按 `char_f1` 差值排序的中文 `evaluation_summary`；缺报告/未配槽位分别返 `422`（码 2 / 码 10），未确认返 `409`（码 6）；确认后平台侧调 OpenAI/Anthropic（`follow_redirects=False`、空 `api_key` 省略鉴权头、防提示词注入边界、部分失败落 `partial`）完成打分并写 R4 审计，盲测映射正确且报告/日志/审计/SQLite 幂等行（仅存紧凑引用）/子进程零 API Key 泄露。
2. **`REQ-EVAL-102`**：Given 工程有 `exp-001` 与 `exp-002`，When 启动试聊后分别以空 `adapter` 或不同非空 `adapter` 再次调 `/playground/start`、发起多轮 `/playground/compare/stream`（含缺参数/未就绪前流错误）、抽题 `/playground/test-sample` 或在跨工程/本工程训练中触发 R6 冲突，Then 空 `adapter` 复用 `200`、非空不同版本返 `409` 不静默杀服务；流前校验失败返 Problem Details JSON；`serve/app.py.tpl` `-> Any` 与 `INFER_LOCK` 预加锁 + `TextIteratorStreamer` 超时保护生效；SSE 顺序推完 `base` 与 `finetuned` 且两路历史独立（兼容旧非流式响应降级）；`status` 含回环 `endpoint_url`/`curl`/`python` 片段；R6 冲突经 `jobs.active_jobs` 附跨工程 `blocking_job`（外部 CLI 锁为 `None`）；UI 盲测 A/B 揭示与投票正常且全部 `check_m1a_fixes.mjs` 锚点通过。
3. **`REQ-EXP-101`**：Given `exp-001` 训练产物，When 调用 `POST /model/exports`（免幂等键 `dry_run=true` 与真实后台导出 `merged`/`gguf`/`ollama`）、`GET /model/exports` 与流式文件下载，Then 后台经 `service.start_detached`（`run_dir=None`，零孤儿 `exp-NNN`）+ `worker.py`（单写日志、禁重试、`_heal_plan()` 限 `train.*`）+ `model_export_cli.py` + `run_export_with_held_lock` 执行（无码 17 双锁与双 Job）；`gguf`/`ollama` 输出目录含 `-{quant}` 不碰撞（`merged` 仍为 `{adapter}-merged`）；量化 `q4_k_m`/`q8_0` 成功后自动删 `model-f16.gguf` 且 `export_manifest.json` 仅含保留文件及准确 SHA-256；`cmd.json`/未注册文件/路径穿越/软链逃逸下载被拒且返回 `nosniff` + 清洗 `Content-Disposition`；`git check-ignore` 拦截未忽略路径。
4. **`REQ-EXP-102`**：Given `Qwen`/`DeepSeek-R1-Distill-Qwen`/`Llama-3`/`Gemma-2`/`GLM-4` 模型及缺失 `llama.cpp` 环境，When 生成导出预览/Modelfile（含 `backend_options.template` 覆写优先级）或调用 `POST /llama-cpp/install`（未确认 / 未核验摘要 / 假包哈希不符 / 非法重定向 / ZipSlip / TarSlip / 软链压缩包 / 超单文件或累计体积 / `convert_hf_to_gguf.py` 校验失败），Then 五系列（含 DeepSeek-R1-Distill-Qwen 优先匹配 DeepSeek）均输出正确配方 template 与 Modelfile 停止词；未确认返 `409`（码 6）；空摘要清单返 `422`（码 10）；两类资产均强制 `follow_redirects=False` 手工逐跳（<=5 跳）HTTPS 白名单、体积上限与哈希不符立即 `unlink`；ZIP/Tar 特殊类型与盘符/反斜杠/NUL 被拒且仅 `llama-quantize` 赋执行位；`importlib.util.find_spec("gguf")` 探测无副作用；设置 `FTFLOW_LLAMA_CPP_DIR` 离线回退及 `which` monkeypatch 可用。
5. **`REQ-EXP-103`**：Given 切换至开发者模式并存在含 `.env`/`.env.local`/`*.pem`/`*.key`/`secrets.json`/`datasets/`/`artifacts/`/软链的工程与 `experiments/sweeps/<key>/` 目录，When 触发 `POST /verify`（`standalone=false/true`）、`GET /export/archive` 与 `GET /sweeps`（含恶意 `key`），Then `verify` 返回 G1–G6 分组结果（注明 `verify.py:7-10` 信任边界）；ZIP 流式导出（`os.walk(followlinks=False)` 剪枝、错误与断连均关闭临时文件）严格排除敏感/数据/权重/`.git` 与全部软链且内存有界；`sweeps` 拒绝穿越/软链；第 5 步挂载 `<ExportDeployPanel>`（保留 `function renderExportStepCard(`）、全部 8 项 `web/scripts/check_*.mjs` 与后端门禁（除基线 2 例已知 VM 用例）退出码 0。
