REQ: REQ-ECO-001

# ADR-0029 M2-A 两阶段 AI 合成数据/蒸馏工作台与币种、定价、Judge 预算修复

- 状态：已接受（2026-12-27）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/{spec,generator,runner,jobs}.py`、`src/ftflow/core/distill_workbench.py`（新建）、`src/ftflow/runtime/{distill,distill_cli}.py`、`src/ftflow/supervisor/service.py`（按需对齐 `KIND_DISTILL` `run_dir=None`）、`src/ftflow/api/{app,routes_projects}.py`、`src/ftflow/api/routes_distill.py`（新建）、`templates/project/distill/teacher.yaml.tpl`（仅最小向后兼容注释同步，无破坏性变动）、`tests/golden/project_schema.json`、`tests/{test_spec,test_spec_task_brief,test_lifecycle,test_distill,test_api_distill,test_api_actions}.py`（按任务新增/扩展，含 `tests/test_distill_workbench.py`、`tests/test_api_distill_workbench.py`）、`web/src/{App.tsx,styles.css}`、`web/src/lib/{api,m2a_helpers}.ts`（后者新建）、`web/src/components/SynthDataWizard.tsx`（新建）、`web/scripts/check_m2a_distill.mjs`（新建）
- 冻结文件（相对 `2c27e44` 零改动）：`pyproject.toml`、`uv.lock`（35 包）、`web/package.json`、`web/pnpm-lock.yaml`、`templates/project/*`（除 `distill/teacher.yaml.tpl` 最小向后兼容注释外全部冻结）、`src/ftflow/core/assets/tutorial/raw.jsonl`、`web/src/components/{DataReports,PlaygroundPanel,ExportDeployPanel,DevExportCard}.tsx`
- 相关：`docs/spec/prd-v1.0.md`（`REQ-ECO-001`、`§6.4`、`§7 NFR-02/NFR-03/NFR-05/NFR-06`、`§12.2`）、`docs/adr/0028-m1e-eval-compare-and-export.md`；`AGENTS.md` §1.1、§2.1–§2.6（R1/R2/R3/R4/R5/R6/R12）、§3.1–§3.6（G1–G6）、§4 #2–#4、§5.1–§5.2、§6.0、§6.7

## 背景

M1-A~E 已打通「我有数据」完整闭环（引导/体检、`.xlsx` 数据工作台、五族选型、持久化流水线、实时监控自愈、多轮评测/Judge、流式双路试聊、导出与独立工程验收），但面向「只有一句想法」无数据用户的 AI 合成/蒸馏链路（`REQ-ECO-001`）在 `2c27e44` 实测核对中仍存在以下断点与安全/计费缺陷：

1. **USD/CNY 跨币种混算与预算字段缺位**：
   - `src/ftflow/core/spec.py:100-104` 的 `Budget` 仅有 `usd: float | None`、`tokens: int | None`、`on_exceed: Literal["stop", "ask"] = "stop"`，无 `currency`、`limit`、`pricing` 或 `token_only` 字段。
   - `src/ftflow/runtime/distill.py:1088-1096` 的 `_check_budget()` 直接比较 `plan.total_cost > budget.usd`，且错误文案把 `budget.usd` 标成 `{plan.currency}`（例如 `qwen` 为 `CNY` 时，会用人民币估算值直接对比美元预算上限）。
   - `distill.py:596-627` 的 `status()` 与 `:1950-1990` 的 `_summarize()` 直接对所有记录的 `row.get("cost")` 求和，`_currency_of()`（`:2286-2291`）仅取首条记录的币种，跨供应商/跨币种混合 trace 会产出失真总价。
2. **默认模型已退役且未收录价格/Anthropic 缺诚实策略**：
   - `src/ftflow/core/generator.py:106` 仍默认 `DEFAULT_TEACHER_MODEL = "deepseek-reasoner"`（而 `distill.py:138-139` 与 `templates/project/distill/teacher.yaml.tpl:14` 均已标注该模型于 2026-07-24 退役并映射到 `deepseek-v4-flash`）。
   - `generator.py:108-119` 的 `DEFAULT_TEACHER_BASE_URLS` 与 `DEFAULT_TEACHER_KEY_ENVS` 均缺少 `"anthropic"`。需注意 **不可盲目向 `distill.py:176-182` 的 `DEFAULT_BASE_URLS` 添加 `"anthropic"`**，否则 `_build_verify_config()`（`:380`）会为缺 `judge_base_url` 的 Anthropic 评委自动回填默认地址，破坏既有安全锁测试 `tests/test_distill.py:1255-1293`。
   - `distill.py:131-174` 的 `PRICE_TABLE` 不含 `"anthropic"`（也不含自定义网关）。当前未收录供应商一律报错退 `EXIT_CONFIG=2`（受 `tests/test_distill.py:244-253` 锁定），缺少「用户自填单价」或显式「仅按 token 限额 + R4 确认」的诚实路径。
3. **LLM-as-Judge 费用完全漏算、复用教师配置且缓存指纹缺项**：
   - `_judge_trace()`（`distill.py:1883-1907`）与 `_judge_anthropic()`（`:1843-1880`）均未返回 `tokens_in`、`tokens_out`、`cost`、`currency`；`estimate()`（`:508-536`）、`_plan_for()`（`:1224-1240`）、`_check_budget()`（`:1088-1104`）、`_base_record()`（`:1658-1687`）、`_cache_payload()`（`:1604-1638`）、`status()`（`:596-627`）与 `reports/distill.json`（`:1950-1990`）均完全漏计评委开销。
   - `_judge_trace()` 第 `:1906` 行错误地将教师 `ctx.cfg` 传入 `_response_from_payload(outcome.body, ctx.cfg, ...)`。
   - `_eval_fingerprint()`（`:1641-1655`）遗漏 `judge_provider` 与 `judge_base_url`，切换评委供应商或端点时可能误复用旧缓存判定。
   - 既有兼容性锁定：`tests/test_distill.py:1071-1106` 使用未设 `judge.pricing` 的 `anthropic` 评委并期望 `distill.run()` 成功，`tests/test_distill.py:1124-1143` 使用覆盖 `http://127.0.0.1:11434/v1` 的未定价本地评委并期望跑至 `EXIT_QUALITY=5`。
4. **默认 `include_reasoning=True` 静默丢弃非推理教师全部样本**：
   - `_filter_records()`（`distill.py:2051,2068-2070`）与 `_dataset_meta()`（`:2125`）硬编码 `bool(cfg.output.get("include_reasoning", True))`；`_rejection_reason()`（`:1943-1944`）无条件将 `trace_source == "none"` 记为 `"no_reasoning"`。使用非推理教师或 `thinking_mode == "answer_only"` 时，未显式关闭该开关会导致全部样本被剔空。
5. **HTTP 重定向/SSRF 防护、进度流、重试与后台契约缺口**：
   - `_build_client()`（`distill.py:1246-1256`）与 `_post_json()`（`:1306-1339`）未设置 `follow_redirects=False`、未拒绝对 `3xx` 的重定向、未对回环 `ollama`/`vllm` 设置 `trust_env=False`（防系统代理劫持或凭据外泄），且 `_classify_http_response()`（`:1273-1303`）未显式拒绝 `3xx`。
   - `_execute()`（`:1566-1579`）无逐条进度输出；`distill_cli.py:31-41` 仅在结束时打印一行汇总，且未将意外异常映射为非重试码（`worker.py:32` 将 `EXIT_RUNTIME=9` 列为 `RETRYABLE_EXITS`，崩溃可能触发付费教师误重试）。
   - `runner.describe_distill()`（`runner.py:295-304`）未支持 `approve` 参数，且 `runner.describe_for_kind()`（`:406-423`）未注册 `KIND_DISTILL`（`distill.run` 失败后人工 retry 会报「未知任务类型」）。
   - `routes_projects.py:137` 的 `DistillRunRequest.concurrency` 上限为 `16`（与 `spec.py:136` 的 `le=64` 不一致），且缺少 `approve: bool = False` 字段。
   - `package_dataset()`（`distill.py:696-745`）与 `_write_training_split()`（`:780-839`）缺少 `paths.assert_no_symlink_chain` 守卫。
6. **缺少两阶段造数据工作台 API 与前端向导**：
   - 当前仅存在 `GET /distill`、`POST /distill/plan`、`POST /distill/run`、`GET /distill/traces`（`routes_projects.py:1279-1359`）；缺少阶段 1 种子查看/编辑/LLM 生成、阶段 2 样本全文预览/编辑/删除（不可变快照）、蒸馏报告读取与一键打包入训 API。
   - `web/src/components/HomeView.tsx:117-133` 的「我只有想法」卡片仅跳对话助手，工作台 `#step-1` 内无两阶段 AI 合成向导组件（现有 `renderDistillCard` 仅在 `dev-tools` / 开发者模式呈现简陋表格，`App.tsx:1344-1425,1966,2108`）。

## 决策

```mermaid
flowchart TD
    subgraph Web["Web 控制面 (web/src/)"]
        SDW["SynthDataWizard.tsx (两阶段向导)"]
        HLP["lib/m2a_helpers.ts (零 import 纯函数)"]
        API["lib/api.ts (增量客户端与 approve)"]
    end
    subgraph APIPy["FastAPI 层 (src/ftflow/api/)"]
        PRJ["routes_projects.py (distill/run 补 approve 与 le=64)"]
        DST["routes_distill.py (seeds / report / samples / package)"]
        APP["app.py (装配 routes_distill)"]
    end
    subgraph Core["领域核心 (src/ftflow/core/)"]
        SPC["spec.py (Budget 扩展 + project_schema.json)"]
        GEN["generator.py (deepseek-v4-flash + anthropic 默认地址)"]
        DWB["distill_workbench.py (种子CRUD/生成/样本不可变编辑/报告)"]
        RUN["runner.py (describe_distill approve + KIND_DISTILL)"]
        JOB["jobs.py (distill 幂等作用域前缀)"]
    end
    subgraph Runtime["执行面 (src/ftflow/runtime/)"]
        DCLI["distill_cli.py (进度 stdout + 防误重试码映射)"]
        DRT["distill.py (双币种/诚实定价/Judge计费/A4推理/SSRF/打包)"]
    end
    subgraph Sup["守护层 (src/ftflow/supervisor/)"]
        SVC["service.py (start_detached 单锁)"]
        WRK["worker.py (单写 job.log_path + 脱敏冲洗)"]
    end

    SDW --> API & HLP
    API --> PRJ & DST
    APP --> PRJ & DST
    PRJ --> RUN & SVC
    DST --> DWB & DRT & JOB
    DWB --> SPC & JOB
    RUN --> SPC
    SVC -. "start_detached" .-> WRK
    WRK -. "PIPE stdout" .-> DCLI
    DCLI --> DRT
    DRT --> SPC
```

*图 1：M2-A 两阶段合成数据与蒸馏预算修复分层架构（触发：`REQ-ECO-001` / `ADR-0029`；严守 `AGENTS.md §3.1` 与 `scripts/fitness_check.sh`——`core/distill_workbench.py` 绝不 import `runtime/distill.py`，由 `api/routes_distill.py` 编排两层）*

```mermaid
sequenceDiagram
    participant U as "用户 (SynthDataWizard)"
    participant API as "routes_distill.py / routes_projects.py"
    participant DWB as "core/distill_workbench.py"
    participant SVC as "service.start_detached"
    participant WRK as "worker.py (单写 log_path)"
    participant CLI as "runtime/distill_cli.py"
    participant DRT as "runtime/distill.py"

    U->>API: "Stage 1: POST /distill/seeds/generate (dry_run=true)"
    API->>DWB: "校验 slot/URL/预算，零联网返回预估"
    U->>API: "Stage 1: POST /distill/seeds/generate (confirm=true, Idempotency-Key)"
    API->>DWB: "follow_redirects=False 调教师 -> 脱敏 -> 快照旧 seeds -> 双锁写入 + R4 审计"
    U->>API: "Stage 1: PUT /distill/seeds (删改种子, Idempotency-Key)"
    API->>DWB: "双锁 + 不可变快照 -> 原子写入 seeds.jsonl"
    U->>API: "Stage 2: POST /distill/plan (含教师+Judge分币种预估与未核价告警)"
    U->>API: "Stage 2: POST /distill/run (approve=true, limit, concurrency<=64)"
    API->>SVC: "start_detached(kind='distill.run', run_dir=None)"
    SVC->>WRK: "拉起 distill_cli（stdout 管道经 scrub_secrets 单写 job.log_path）"
    WRK->>CLI: "python -m ftflow.runtime.distill_cli --approve"
    CLI->>DRT: "run(..., on_progress=stdout JSONL)"
    DRT-->>CLI: "写入新 distill/traces/vNNN.jsonl 与 reports/distill.json"
    U->>API: "Stage 2: PUT/DELETE /distill/samples/{id} (Idempotency-Key)"
    API->>DWB: "另存新版本 vNNN+1.jsonl（不原地覆盖旧 trace）"
    U->>API: "Stage 2: POST /distill/package (confirm=true, to_training=true)"
    API->>DRT: "package_dataset(..., to_training=true)（备份+R2重叠回滚+symlink守卫）"
```

*图 2：两阶段合成 → 不可变快照 → 审批跑批 → 样本精修 → 打包入训时序*

### 决策 A1：两阶段合成工作流、不可变版本快照与分层边界

- **两阶段闭环**：
  - **阶段 1（想法 → 可编辑种子）**：用户填写 1 句业务目标与目标条数，先经 `POST /api/projects/{name}/distill/seeds/generate`（`dry_run=true`，免 `Idempotency-Key`）零联网预估；确认后带 `confirm=true` 与 `Idempotency-Key` 调 `settings.resolve_slot(root, "distill_teacher")` 生成候选种子并写入 `distill/tasks/seeds.jsonl`（同步在 `distill/tasks/snapshots/<stamp>-<seq>.jsonl` 归档旧版，写 R4 审计 via `lifecycle.append_project_audit`）。用户随后可经 `GET/PUT /api/projects/{name}/distill/seeds` 增删改种子列表（每次保存先快照旧版、再原子 `os.replace`）。
  - **阶段 2（确认种子 → 跑批 → 精修 → 入训）**：支持设置风格/系统提示摘要（可选）、目标条数（`limit`）、并发（`1..64`）、预算与币种、是否启用 LLM Judge 与 R4 显式确认（`approve=true`）；生成结束后在 `GET /api/projects/{name}/distill/samples` 查看完整 `content`、`reasoning_content`、`verdict`、`judge`、`error`（经 `settings.scrub_secrets` 脱敏，支持分页与状态/来源筛选）；通过 `PUT`/`DELETE /api/projects/{name}/distill/samples/{sample_id}` 修改或剔除样本时**绝不原地覆盖旧 `vNNN.jsonl`**，而是写入新不可变版本 `distill/traces/vNNN+1.jsonl`（记录 `edited_from` / `edited_at` / `audit_ref`）；最后经 `POST /api/projects/{name}/distill/package`（`confirm=true`）调用 `distill.package_dataset(..., to_training=True)`（沿用 `_backup_validated` + R2 `audit.audit_overlaps` 重叠回滚，并补齐 `paths.assert_no_symlink_chain` 守卫）。
- **严格分层与双锁顺序**：
  - `src/ftflow/core/distill_workbench.py` **禁止 import `ftflow.runtime`**（满足 `scripts/fitness_check.sh`）；它仅依赖 `core/{audit,errors,lifecycle,locks,paths,runner,settings,spec}` 及标准库/`httpx`/`yaml`。
  - `src/ftflow/api/routes_distill.py` 作为协议层编排 `core/distill_workbench.py`（种子、样本快照、报告）与 `runtime/distill.py`（`package_dataset`），挂载进 `src/ftflow/api/app.py:399-412`。
  - 全部写操作遵循仓库统一双锁顺序（对齐 `core/data_workbench.py:645,694,873`）：`(runner.project_lock(name), f"edit:{name}")`。
  - 幂等作用域（对齐 `core/jobs.py:562-610`）：在 `_EXACT_PROJECT_SCOPE_PREFIXES` 增补 `"distill_seeds:"`、`"distill_seeds_gen:"`、`"distill_package:"`（既有 `"distill:"` 保留），在 `_PREFIX_PROJECT_SCOPES` 增补 `"distill_sample:"`（作用域 `f"distill_sample:{name}:{sample_id}"`）。
- **模板与默认值**：
  - `src/ftflow/core/generator.py:106` 将已退役的 `DEFAULT_TEACHER_MODEL = "deepseek-reasoner"` 更新为 `"deepseek-v4-flash"`；`DEFAULT_TEACHER_BASE_URLS` 增补 `"anthropic": "https://api.anthropic.com"`、`DEFAULT_TEACHER_KEY_ENVS` 增补 `"anthropic": "ANTHROPIC_API_KEY"`。
  - **关键兼容约束**：`src/ftflow/runtime/distill.py:176-182` 的 `DEFAULT_BASE_URLS` **保持不含 `"anthropic"`**，以防止 `_build_verify_config()`（`:380`）为未配置 `judge_base_url` 的 Anthropic 评委自动回填默认地址，严格保护 `tests/test_distill.py:1255-1293`。
  - `templates/project/distill/teacher.yaml.tpl` 仅做最小向后兼容注释更新（补全 `anthropic` 与 `deepseek-v4-flash` 提示），不破坏 `tests/test_lifecycle.py:87-88` 的动态 `overview.lock_drift` / `paths.template_hash()` 校验。

### 决策 A2：向后兼容 `Budget` Schema 与严格分币种核算（严禁跨币种求和）

- **`src/ftflow/core/spec.py` 扩展（`extra="forbid"`）**：
  - 新增 `BudgetPricing(Strict)`：`input_per_million: float = Field(ge=0)`、`output_per_million: float = Field(ge=0)`、`currency: Literal["USD", "CNY"] = "USD"`、`source: str = Field(min_length=1, max_length=300)`、`verified_on: str = Field(default="", max_length=64)`。
  - 增量扩展 `Budget(Strict)`（保留 `usd`、`tokens`、`on_exceed` 原名与语义）：
    - `usd: float | None = Field(default=None, ge=0)`（旧字段完整保留，兼容 `tests/test_spec.py:41` 及既有 YAML）
    - `limit: float | None = Field(default=None, ge=0)`
    - `currency: Literal["USD", "CNY"] | None = None`
    - `tokens: int | None = Field(default=None, ge=0)`
    - `token_only: bool = False`
    - `pricing: BudgetPricing | None = None`
    - `on_exceed: Literal["stop", "ask"] = "stop"`
  - 新增 `_budget_errors(project)`（挂入 `_semantic_errors`，`spec.py:376`）做 RFC 6901 字段级互斥校验：
    - `budget.usd is not None and budget.currency == "CNY"` → `/distill/budget/currency` 报错（禁止用 `usd` 配 `CNY`，请改用 `limit`）。
    - `budget.usd is not None and budget.limit is not None` → `/distill/budget/limit` 报错（二选一）。
    - `budget.token_only and budget.tokens is None` → `/distill/budget/tokens` 报错（`token_only=true` 必须显式指定 `tokens` 上限）。
  - 同步更新 `tests/golden/project_schema.json`，确保 `tests/test_spec_task_brief.py:139-156` 与 `tests/test_lifecycle.py:84-85` 通过。
- **币种解析与隔离规则**：
  - 有效预算上限：`usd` 非空 → `(usd, "USD")`；否则 `limit` 非空 → `(limit, currency or "USD")`；否则 `(None, currency)`。
  - **绝不跨币种混算或自动套用虚构汇率**：
    - `_check_budget()` 按币种分桶 `costs_by_currency: dict[str, float]`（聚合教师 + 已定价评委）。若设定了金额预算 `(cap, cap_currency)`：同币种分桶超限按 `on_exceed` 抛 `EXIT_BUDGET=14` 或 `EXIT_APPROVAL=6`；若出现**与预算币种不一致的已定价开销**（例如预算 `USD` 但教师或评委为 `CNY`），不折算汇率，**fail-closed** 报 `EXIT_CONFIG=2`（若在 `estimate`/`run` 预检，提示统一预算币种或改为 `token_only` + 显式审批）。
    - `status()`、`_summarize()`、`reports/distill.json` 保留旧键 `cost` / `spend` / `currency`（当且仅当全部开销同币种时为该币种总额；若存在多币种，`cost`/`spend` 置 `None`、`currency` 置 `"MIXED"`），并新增 `costs_by_currency`、`judge_costs_by_currency`、`teacher_costs_by_currency`、`judge_tokens_in`、`judge_tokens_out`、`unpriced_currencies`/`has_unpriced` 字段，UI 按币种分项渲染，绝不相加。

### 决策 A3：诚实定价策略（严禁编造官方价格）与完整 LLM-as-Judge 计费

- **教师定价优先级（无伪造价格）**：
  1. `distill/teacher.yaml` 的 `pricing:`
  2. `project.yaml` 的 `distill.budget.pricing`
  3. 内置 `PRICE_TABLE[provider]`（**明确不收录 `"anthropic"`**，也绝不编造任何未核验官方单价）
  4. 仅当用户显式开启 `budget.token_only=True` 且设置了 `budget.tokens` 时，允许以 `price_in=0.0, price_out=0.0, price_source="token_only（未配置单价，仅按 token 限额）", price_verified_on="", unpriced=True` 继续估算，并在 `distill.run()` 中强制要求 R4 `approve=True`（即使存在 `budget.tokens` 也不能跳过审批，因为法币金额未知）。
  5. 其余未收录供应商/自定义网关一律 **fail-closed 退 `EXIT_CONFIG=2`**，错误提示明确包含 `pricing`（完全保护既有锁测试 `tests/test_distill.py:244-253`）。
- **LLM-as-Judge 计费、配置隔离与指纹修复**：
  - 修复 `_judge_trace()`（`distill.py:1906`）：禁止复用教师 `ctx.cfg`，构造独立 `judge_cfg` 传给 `_response_from_payload()`。
  - 修复 `_eval_fingerprint()`（`distill.py:1641-1655`）：补入 `judge_provider` 与 `judge_base_url`，防止切换评委后误命中旧缓存。
  - 评委单价解析：
    1. `teacher.yaml:judge.pricing`（显式优先）
    2. 若 `judge_provider` 在 `PRICE_TABLE` 内 → 使用 `PRICE_TABLE[judge_provider]`
    3. 若 `judge_provider` 为空且 `judge_base_url` 为回环地址（`127.0.0.1` / `localhost` / `::1`） → 本地免费 `0.0 USD`
    4. 若 `judge_provider` 为空且未覆写 `judge_base_url` → 沿用教师单价表
    5. 其余未收录评委（如未填 `judge.pricing` 的 `anthropic` 或第三方网关）→ **严禁编造价格**，也不破坏既有兼容性锁（`tests/test_distill.py:1071-1106` 与 `:1124-1143`）：记录 `judge_tokens_in`/`judge_tokens_out`、`judge_cost=0.0`、`judge_price_unverified=True`、`judge_currency=None`，在 `estimate()` / `assumptions` / `reports/distill.json` 与前端 UI 显式告警；在 Web 端发起未核价评委跑批时提示用户填写单价或勾选 R4 确认（`approve=True`）。
  - `_judge_trace()` 与 `_judge_anthropic()` 返回结构增量包含 `tokens_in`、`tokens_out`、`cost`、`currency`、`price_unverified`；随 `record["judge"]`、`cache["eval"]["judge"]`、`status()`、`reports/distill.json` 全链路落盘并纳入 `estimate()` / `_plan_for()` / `_check_budget()` 的分币种估算。

### 决策 A4：`include_reasoning` 兼容矩阵与拒因修正

| 配置状态 | `thinking_mode` | 是否判定为推理教师 | `_filter_records()` 是否剔除 `trace_source == "none"` | `_rejection_reason()` 是否标 `"no_reasoning"` |
| --- | --- | --- | --- | --- |
| 显式 `output.include_reasoning: true` | 任意 | 任意 | **是**（保护 `tests/test_distill.py:379,785`、`tests/test_spec.py:46`） | **是** |
| 显式 `output.include_reasoning: false` | 任意 | 任意 | **否**（保留无思考链样本） | **否** |
| 省略 `include_reasoning` | `"answer_only"` | 任意 | **否** | **否** |
| 省略 `include_reasoning` | `"full"` | 是（模型名含 `reasoner`/`r1`/`qwq`/`o1`/`o3`/`o4-mini`/`thinking` 或 `params.thinking.type == "enabled"`） | **是** | **是** |
| 省略 `include_reasoning` | `"full"` | 否（如普通对话模型） | **否**（避免静默丢空全部样本） | **否** |

- `summary["degraded"]` 与 `status()["degraded"]` 继续按信息性指标统计 `status == "ok" and trace_source == "none"`（兼容 `tests/test_distill.py:384`）。
- `_dataset_meta()`（`distill.py:2125`）记录实际生效的 `include_reasoning`（布尔）与 `include_reasoning_mode`（`"explicit"` 或 `"auto"`）。

### 决策 5：SSRF/重定向防御、单写进度输出、retry 与 `run_dir=None` 对齐

- **SSRF / 重定向防护（教师、评委、阶段 1 种子生成统一执行）**：
  - 所有远端 HTTP 客户端显式设 `follow_redirects=False`；`_classify_http_response()`（`distill.py:1273-1303`）对 `300 <= status < 400` 立即返回 `HttpOutcome(None, "禁止重定向：HTTP ...")`，绝不自动跟随携带 `Authorization`/`x-api-key` 的跳转。
  - `trust_env=False` **仅**在目标 URL 为回环地址（`127.0.0.1` / `localhost` / `::1`）且 provider 为 `ollama` / `vllm` 时启用，避免本机代理拦截回环推理流量，同时不破坏云端用户显式配置的合法 `HTTPS_PROXY`。
  - 远端请求前经 `settings.validate_url` 校验（拒非 `http/https`、控制字符、userinfo、query/fragment）；对 `core/distill_workbench.py` 中的阶段 1 种子生成同样强制 `follow_redirects=False`、非空 API Key 脱敏（`settings.scrub_secrets`）与远端 HTTPS 推荐/提示。
- **单写进度输出与防付费误重试**：
  - `worker.py:185-190,723` 已以 `"w"` 模式单写 `job.log_path` 并逐行经 `ws_settings.scrub_secrets` 冲洗子进程 `stdout/stderr`。因此 `distill.run(..., on_progress=...)` 通过回调输出结构化进度，`distill_cli.py` 将单行 `[distill-progress] <json>` 打印到 `sys.stdout`（`flush=True`），**零双写 `job.log_path`**、零跨平面 import。
  - `distill_cli.py` 将未预期的 `Exception` 及 `EXIT_RUNTIME=9` 收敛为非重试码 `distill.EXIT_TEACHER=15`（防止命中 `worker.py:32` 的 `RETRYABLE_EXITS={9, 125}` 导致付费教师静默重跑扣费）。
- **retry 注册与孤儿 `exp-NNN` 清理**：
  - `runner.describe_distill(project_dir, *, limit=None, concurrency=None, approve=False)` 支持 `--approve`；`runner.describe_for_kind()`（`:406-423`）注册 `KIND_DISTILL`。
  - `service.start_detached()`（`supervisor/service.py:224-237`）对 `KIND_DISTILL` 参照 `KIND_MODEL_EXPORT` 传入 `run_dir=None`（避免白白占用 `experiments/exp-NNN`；`jobs.py` 与 `worker.py` 已全面兼容 `run_dir=None`）。
  - `routes_projects.py:137` 将 `DistillRunRequest.concurrency` 放宽至 `le=64`（对齐 `spec.py:136`），并增加 `approve: bool = False`。

### 决策 6：前端两阶段向导与 M1-A~E 锚点保全

- 新建零 `import`、符合 Node 22 原生可擦除 TS 语法的 `web/src/lib/m2a_helpers.ts`（负责多币种金额格式化、未核价告警判断、推理教师提示、种子 JSONL 校验、样品状态标签与 CLI 参数清洗）。
- `web/src/lib/api.ts` 仅做增量扩展（`startDistill` 可选 `approve` 参数、阶段 1/2 新类型与客户端方法），完整保留全部 M1 导出与辅助函数。
- `web/src/styles.css` 仅在末尾追加使用 CSS 主题令牌的新样式（非主题块零 `#hex` / `rgba?(`）。
- 新建 `web/src/components/SynthDataWizard.tsx`（含阶段 1 想法→种子生成与增删改、阶段 2 风格/条数/币种预算/Judge/R4 确认→起跑与进度→样本全文预览编辑删除→一键打包入训；严守零 `#hex`/`rgba?(`/TS `any`/`window.confirm`/`new EventSource`/`dangerouslySetInnerHTML`，使用 `onAuthErrorRef` 与切工程 epoch 重置防竞态）。
- `web/src/App.tsx` 仅在 `#step-1` 内 `<DataLabPanel />` 后挂载 `<SynthDataWizard />`（简洁模式可折叠或按钮直达），**逐字保留**：`ExportDeployPanel`（1 处）、`DevExportCard`（2 处）、`PlaygroundPanel`（3 处）、`DataReports`（3 处）、`function renderTrainConflictBanner()`、`function renderExportStepCard(projectName: string, simpleMode: boolean)`、`<details className="card dev-tools">`（在 `showInlineSlug ?` 之前闭合）、`id="step-1"`~`id="step-5"`、零 `[✓✗]`、零 `new EventSource`（全站仅 `src/lib/chat.ts` 保留 1 处）。
- 新建 `web/scripts/check_m2a_distill.mjs` 并确保既有全部 8 项 `check_*.mjs` 全绿。

## 被否方案

- **在 `PRICE_TABLE` 中填入推测或记忆中的 Anthropic 官方单价**：违反事实诚实准则（无实时官方核验）；改为留空并 fail-closed / 支持自填 `pricing:` 或 `token_only` + R4 确认。
- **使用硬编码汇率把 CNY 自动折算成 USD**：汇率随时间波动且会误导预算决策；改为严格分币种分桶 `costs_by_currency`，跨币种预算 mismatch 直接 fail-closed。
- **向 `distill.py:176-182` 的 `DEFAULT_BASE_URLS` 直接加入 `"anthropic"`**：会触发 `_build_verify_config()`（`:380`）替未配 `judge_base_url` 的 Anthropic 评委自动回填默认地址，破坏 `tests/test_distill.py:1255-1293`。
- **把种子/样本编辑逻辑放进 `core/distill_workbench.py` 并反向 import `runtime/distill.py`**：直接违反 `AGENTS.md §3.1` 与 `scripts/fitness_check.sh`；改为 `api/routes_distill.py` 同时调用两层。
- **原地覆写 `distill/tasks/seeds.jsonl` 或 `distill/traces/vNNN.jsonl`**：违反 `AGENTS.md §2.3 #1` 不可变版本底线；改为先归档快照（种子）与另存 `vNNN+1.jsonl`（trace）。
- **让 `distill_cli.py` 直接以 `"a"` 模式打开 `job.log_path` 写进度**：与 `worker.py:723` 的 `"w"` 模式产生双写竞争并绕过 `scrub_secrets`；改为打印结构化单行到 `sys.stdout`。
- **对所有缺 `include_reasoning` 键的配置一律无条件设为 `True`**：导致普通非推理教师静默丢空全部样本；改为基于显式值 → `answer_only` → 推理教师识别的三级兼容规则。
- **为了兼容未定价 Judge 在 `load_teacher()` 阶段直接抛 `EXIT_CONFIG=2`**：会破坏既有安全测试 `tests/test_distill.py:1071-1106` 与 `:1124-1143`；改为诚实标记 `judge_price_unverified=True` 并显式告警 + Web 端 R4 确认。

## 后果与回滚

- **正面后果**：补齐 `REQ-ECO-001` 完整两阶段造数据工作台；彻底消除 USD/CNY 混算与 LLM-as-Judge 费用盲区；消灭退役模型默认值 `deepseek-reasoner`；保护非推理教师样本不被静默丢空；补齐 SSRF/重定向/凭据脱敏/防付费误重试/符号链接链守卫与 `distill.run` 人工重试支持。
- **兼容性影响**：`Budget` 为纯增量扩展，`budget.usd` 保持不变；`DEFAULT_BASE_URLS` 不含 `"anthropic"` 保持安全隔离锁；显式 `include_reasoning: true` 保持严格过滤；未定价供应商（非 `token_only`）仍报 `EXIT_CONFIG=2`；未定价评委不阻断既有 `test_distill.py:1106,1143`；`DistillRunRequest` 保持向后兼容（`approve=False` 默认值），全部 8 项既有 `check_*.mjs` 锚点零破坏。
- **风险与遗留**：`REQ-ECO-002`（双模型源进度下载）、`REQ-ECO-003`（公开数据集检索）、`REQ-ECO-004/005`（对话助手分流与深链）属后续 M2-B/M2-C 任务，不在本 ADR 范围内；`HomeView.tsx` 的「我只有想法」入口在 M2-A 保持原路径或仅增轻量说明，避免提前耦合对话助手改动。
- **回滚**：按 Tasks 1–6 独立提交，任一任务可独立 `git revert`；无破坏性 SQLite schema 变更（仅在 `jobs.py` 扩展幂等前缀列表，在 `spec.py` 增量加可选字段）。

## 验收判据（GWT）

1. **`REQ-ECO-001`（Spec 与向后兼容）**：Given 旧 YAML 含 `budget: {usd: 20, tokens: 5000000, on_exceed: stop}` 或新 YAML 含 `budget: {limit: 50, currency: CNY}` 或 `token_only: true`（带/不带 `tokens`）或非法 `usd + currency: CNY`，When 执行 `validate_mapping()` 与 schema 快照测试，Then 旧 YAML 与合法新 YAML 0 错误、`usd + CNY`/`usd + limit`/`token_only` 缺 `tokens` 返回精确 JSON Pointer 错误、`tests/golden/project_schema.json` 一致且 `generator.py` 默认生成 `deepseek-v4-flash`。
2. **`REQ-ECO-001`（币种隔离、诚实定价与 Judge 计费）**：Given `qwen`（CNY）搭配 USD 预算、未收录 `anthropic`/自定义教师（分别无 pricing、带自定义 pricing、带 `token_only=true + tokens`）、以及开启 OpenAI/Anthropic 评委，When 执行 `estimate()` 与 `run()`，Then 混币种预算 fail-closed 退 `EXIT_CONFIG=2` 且 `status()`/`reports/distill.json` 分桶返回 `costs_by_currency` 绝不混加；无价格且非 `token_only` 退 `2` 并提 `pricing`；`token_only` 须 `approve=True`（否则退 `6`）；Judge 的 `tokens_in`/`tokens_out`/已核价 `cost` 与 `currency` 计入预算/trace/缓存/报告，`_judge_trace` 不再传教师 `ctx.cfg`，`_eval_fingerprint` 包含 `judge_provider`/`judge_base_url`，未定价 Judge 诚实标 `judge_price_unverified=True` 且不编造单价（既有 `test_distill.py:1071-1143` 全绿）。
3. **`REQ-ECO-001`（`include_reasoning` A4 与 SSRF/进度/防误重试）**：Given 教师返回 `trace_source == "none"`，When 分别配置显式 `include_reasoning: true`、显式 `false`、`answer_only`、省略键+推理教师、省略键+非推理教师，Then 严格命中 A4 矩阵且 `_rejection_reason()` 不再误标 `"no_reasoning"`；模拟 `302` 重定向与回环 `ollama` 代理环境时，`follow_redirects=False` 拒绝重定向且仅回环启用 `trust_env=False`；`distill_cli.py` 逐条输出脱敏进度 JSON 到 `stdout` 且意外异常收敛为码 `15` 不误重试；`describe_for_kind(proj, "distill.run")` 可重建命令。
4. **`REQ-ECO-001`（两阶段 API 与不可变快照）**：Given 已配或未配教师槽位的工作区，When 走完 `POST /distill/seeds/generate`（先 `dry_run=true` 再 `confirm=true`）→ `GET/PUT /distill/seeds` → `POST /distill/run`（`approve=true`, `concurrency=64`）→ `GET /distill/report` → `GET /distill/samples` → `PUT/DELETE /distill/samples/{id}` → `POST /distill/package`（`confirm=true`, `to_training=true`），Then 种子与 trace 均保留旧不可变快照、双锁按 `(project-{name}, edit:{name})` 顺序、符号链接逃逸被拒、全部错误与返回内容零密钥泄露、打包触发 R2 备份/重叠回滚。
5. **`REQ-ECO-001`（前端向导与门禁）**：Given 打开项目 `#step-1`，When 使用 `SynthDataWizard` 完成两阶段操作（含未核价、非推理教师、混币种提示与切工程重置），Then 界面清晰展示阶段 1/2 状态、币种分项金额与 R4 确认，且 `pnpm -C web build`、全部 **9 项** `web/scripts/check_*.mjs`（含新 `check_m2a_distill.mjs`）、`uv run ruff check .`、`uv run mypy`、`bash scripts/fitness_check.sh` 与 `uv run pytest`（除已知 VM 基线失败外）全部通过。
