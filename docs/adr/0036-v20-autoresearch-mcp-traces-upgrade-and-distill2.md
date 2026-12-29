REQ: REQ-V20-001, REQ-V20-002, REQ-V20-003, REQ-V20-004, REQ-V20-005

# ADR-0036 v2.0 Safe-AutoResearch、换底座回归、Trace 导入脱敏、精简 `/mcp` 与 Distill 2.0

- 状态：Accepted (v2.0)（2026-12-29）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/{autoresearch,upgrade_regression,trace_import,distill_v2,audit,jobs,selector}.py`、`src/ftflow/api/{routes_ops,routes_models,routes_data,routes_mcp,routes_distill,app}.py`、`scripts/export_openapi.py`、`tests/test_openapi_contract.py`、`web/src/lib/api.generated.ts`、`web/src/components/AdvancedLabsPanel.tsx`、`skills/ftflow/SKILL.md`、`AGENTS.md §1.1 / §1.3`、对应契约与离线单测
- 既有底座：`src/ftflow/core/spec.py`（Canonical Spec、Strict 边界与 `lora_rank` 语义）、`src/ftflow/core/rft_graders.py`（`allow_python_sandbox` fail-closed）、`src/ftflow/api/app.py`（`--token` Bearer 中间件与 `chat.db` 审批存储）、`src/ftflow/agent/tools.py`（既有内部 26 工具 `TOOL_REGISTRY`，本决策**不对外暴露**）、`scripts/fitness_check.sh`（零棘轮分层门禁）
- 相关：`AGENTS.md` §1.1–§1.3、§2.4（信任边界）、§2.6（R1/R2/R3/R4/R6/R9）、§3.1–§3.5、§3.6（G1–G6）、§6.0、§6.3；ADR-0029（两阶段蒸馏与预算）、ADR-0031（对话审批卡片与 `chat.db`）、ADR-0034（零新依赖跨平台底座）、ADR-0035（M5 多引擎、RFT Grader DSL 与 Tool-Calling 安检）

## 背景

M5（ADR-0035）补齐多引擎 SPI、RFT Grader DSL、Tool-Calling 安检与 VLM 双文件导出后，外部 Coding Agent 与工程迭代仍面对 5 个关键闭环缺口：

1. **缺乏受控自动实验循环**：过夜迭代超参与失败样本合成若无预算硬顶、参数白名单、R2 防泄漏门禁与无损回滚，易引发费用失控、原地覆盖 `lora_rank` 权重或引入评测泄漏。
2. **新基座发布后的升级决策缺少定量对比**：缺少记录 `test.jsonl` SHA-256 计划摘要、执行三路快照对比（旧微调 vs 新基座 vs 新微调）并不可变归档报告的流程，容易盲目重训或误退化上线。
3. **生产 Trace 回流存在体积炸弹与隐私泄漏风险**：Langfuse / Phoenix / OpenAI JSONL / LiteLLM 日志缺乏有界解析、重复系统提示自动剔除、线性时间 PII 脱敏/阻断门禁，且缺少入训前与 `test.jsonl` 的防泄漏过滤。
4. **外部 Coding Agent 接入 HTTP MCP 暴露面过大**：直接暴露内部 `TOOL_REGISTRY` 的 26 个细粒度工具会撑爆上下文并放大越权风险；缺少仅回环可访、固定协议版本、响应 4 KB 压缩脱敏与 L3 仅发起审批的精简 `/mcp` 端点。
5. **蒸馏缺少端到端策略与可验证分组排序能力**：On-Policy Distillation（OPD）需阻断闭源商业 API 主机及 URL 内嵌凭据，Self-Distillation Fine-Tuning（SDFT）需主动预警灾难性遗忘风险，RULER 组内相对评分需杜绝 HTTP 端执行 `python_sandbox`。

## 决策

```mermaid
flowchart TD
    subgraph CLIENT["外部客户端与边界 (Loopback + Bearer)"]
        AGENT["Coding Agent (Claude Code / Cursor / Codex)"]
        UI["Web / CLI / Automation"]
    end

    subgraph API["控制面路由与安全边界 (src/ftflow/api/)"]
        MCP["routes_mcp.py: POST /mcp (2025-03-26, 9 工具, <=4096B)"]
        OPS["routes_ops.py: /autoresearch/*"]
        MOD["routes_models.py: /upgrade-regression/*"]
        DAT["routes_data.py: /data/traces/*"]
        DIS["routes_distill.py: /api/projects/{name}/distill/v2/plan + /api/distill/v2/ruler/score"]
        APP["app.py: Bearer --token + Loopback Host/Origin + chat.db"]
        APP -. "中间件与审批存储" .-> MCP
    end

    subgraph CORE["领域核心 (src/ftflow/core/, 零反向依赖)"]
        AR["autoresearch.py: Decimal 预算 + 白名单 + R9"]
        UR["upgrade_regression.py: 3 路判决 + expected_test_sha256 校验"]
        TI["trace_import.py: 有界解析 + 线性 PII + R2 双过滤"]
        DV2["distill_v2.py: OPD/SDFT 计划 + RULER 评分"]
        RG["rft_graders.py: allow_python_sandbox=False"]
    end

    AGENT --> MCP
    UI --> OPS
    UI --> MOD
    UI --> DAT
    UI --> DIS
    MCP --> RG
    OPS --> AR
    MOD --> UR
    DAT --> TI
    DIS --> DV2
    DV2 -. "禁 HTTP python_sandbox" .-> RG
```

*图 1：v2.0 五大组件分层与信任边界流向：外部 Coding Agent 经回环限定与 Bearer 鉴权的精简 Streamable HTTP `/mcp`（9 粗粒度工具，不暴露内部 26 工具）及既有 REST 前缀进入控制面，所有核心判定与 fail-closed 护栏下沉至 `src/ftflow/core/`，HTTP 层一律强制 `allow_python_sandbox=False`（触发：`REQ-V20-001..005` / `ADR-0036` / `AGENTS.md §2.4`、`§2.6 R1/R2/R4/R9`、`§3.1`、`§3.5`、`§6.3`）。*

### D1：Safe-AutoResearch（`REQ-V20-001`）

- **模块**：`src/ftflow/core/autoresearch.py`、`src/ftflow/api/routes_ops.py`
- **API 路由**：
  - `POST /api/projects/{name}/autoresearch/plan`（只读生成实验轮次与预算计划）
  - `GET /api/projects/{name}/autoresearch`（列出历史运行）
  - `POST /api/projects/{name}/autoresearch`（启动/创建运行）
  - `GET /api/projects/{name}/autoresearch/{run_id}`（读取单次运行状态与轮次明细）
  - `POST /api/projects/{name}/autoresearch/{run_id}/rounds`（推进/登记实验轮次）
  - `POST /api/projects/{name}/autoresearch/{run_id}/rollback`（无损回滚至基准或指定轮次）
- **核心契约与红线**：
  - `run_id` 严格校验正则 `^ar-[0-9a-f]{12}$`，防止路径穿越与标识符注入；
  - 预算硬顶统一采用 `Decimal` 精确计算（规避浮点累计误差），达到上限或连续无增益分别落终态 `stopped_budget` / `stopped_converged`；
  - 参数变异限定在 `MUTATION_WHITELIST` 7 项：`learning_rate`、`lora_rank`、`num_epochs`、`cutoff_len`、`batch_size`、`grad_accum`、`failure_synth_count`；
  - `propose_next_mutation` 在生成 `session.next_mutation` 时，若变更 `lora_rank` 则写入 `requires_fresh_exp: True`（不直接位于 `autoresearch/plan` 顶层或 `AutoResearchRoundRecord`），提醒新建实验而非跨 rank 续训或原地覆盖旧 adapter（`AGENTS.md §2.6 R9`）；
  - 入训前强制执行 R2 重叠审计（fail-closed）；写盘与推进高成本轮次需满足 R4 `confirm=true`；
  - `rollback_autoresearch` 采用非破坏性回滚：仅在 `session.json` 中记录 `status="rolled_back"`、`rolled_back_to_round`、`rolled_back_at`、`stop_reason`、清空 `next_mutation` 并追加 `autoresearch.rollback` 审计记录，**不修改 `project.yaml`**，亦不删除历史 `exp-NNN` 或数据版本 `vNNN`（`AGENTS.md §2.3`、`§6.7 #6`）。

### D2：Model Upgrade Regression Suite（`REQ-V20-002`）

- **模块**：`src/ftflow/core/upgrade_regression.py`、`src/ftflow/api/routes_models.py`
- **API 路由**：
  - `POST /api/projects/{name}/upgrade-regression/plan`（生成三路对比计划与冻结评测集指纹）
  - `POST /api/projects/{name}/upgrade-regression/compare`（提交/计算三路对比报告）
  - `GET /api/projects/{name}/upgrade-regression`（列出项目回归报告）
  - `GET /api/projects/{name}/upgrade-regression/{report_id}`（读取指定不可变报告）
- **核心契约与红线**：
  - `report_id` 严格校验正则 `^upg-[0-9a-f]{12}$`；
  - 三路对比判决集合固定为 5 类枚举：`use_new_base_directly`、`need_new_finetune`、`upgrade_and_finetune`、`keep_old`、`inconclusive`；
  - 评测报告以不可变双格式写入 `reports/upgrade_regression/*.{json,md}`（只增不覆写）；
  - `plan_model_upgrade`（`/upgrade-regression/plan`）计算并返回 `datasets/validated/test.jsonl` 的 SHA-256（文件缺失时仅输出 warning）；
  - Wave 6 / Wave 7 加固：`UpgradeCompareRequest` 支持可选 `expected_test_sha256`（64 位十六进制 SHA-256，校验后转小写）；传入时 `compare_three_way`（`/upgrade-regression/compare`）经轻量级 R2 哈希辅助 `_hash_frozen_test_only`（受 `MAX_TEST_SPLIT_BYTES = 50 MiB` 上限约束）重新读取并核对 `datasets/validated/test.jsonl` 的 SHA-256：缺失或不匹配 fail-closed 抛出 `EXIT_LEAK`（退出码 `11`），总字节数 `> MAX_TEST_SPLIT_BYTES`（`50 MiB`）抛出 `EXIT_PARSE`（退出码 `3`），`datasets/validated` 或 `test.jsonl` 命中符号链接链（`paths.assert_no_symlink_chain`）抛出 `EXIT_CONFIG`（退出码 `2`），报告记录 `test_sha256_verified`（校验通过为 `True`，未传为 `None`）；Markdown 导出（`_render_markdown`）对样本 prompt 采用动态反引号围栏（`_inline_code`），并对指标名先转义 `\`→`\\` 再转义 `|`→`\|`（并将 `\r`/`\n` 替换为空格），防止表格与代码围栏逃逸。

### D3：Trace Importer + PII Guard（`REQ-V20-003`）

- **模块**：`src/ftflow/core/trace_import.py`、`src/ftflow/api/routes_data.py`
- **API 路由**：
  - `POST /api/projects/{name}/data/traces/parse`（只读解析、诊断与脱敏预览）
  - `POST /api/projects/{name}/data/traces/import`（快照后写入受控数据集版本）
- **格式与边界常量**：
  - 支持输入格式：`langfuse`、`phoenix`、`openai_jsonl`、`litellm`、`auto`；
  - `MAX_TRACE_BYTES = 20 * 1024 * 1024`（超限返 HTTP `413`）；
  - `MAX_TRACE_ROWS = 20_000`（超限直接拒退 `EXIT_PARSE`，不截断）；
  - `MAX_TRACE_DEPTH = 32`（迭代词法扫描与对象复核，超限直接拒退 `EXIT_PARSE`，不截断）；
  - `REPEATED_SYSTEM_RATIO = 0.5`（当 `len(conversations) >= 2` 且 `count >= 0.5 * len(conversations)` 时视为重复系统提示；默认 `strip_system_prompt="repeated"` 下自动剔除并计入 `stripped_system_count`，不输出 warning；`strip_system_prompt` 支持 `none`/`repeated`/`all`）。
- **线性 PII 防护与数据红线**：
  - 全量采用线性时间检测器（避免回溯 ReDoS），覆盖 5 类占位符：`[EMAIL]`、`[CN_PHONE]`、`[CN_ID]`、经 Luhn 校验的 `[CARD]` 及 `[SECRET]`；
  - `pii_mode` 支持 3 种模式：`detect` / `redact` / `reject`（默认 `redact`）；`detect` 模式下若命中 `[SECRET]`，预览阶段不回显原文、导入阶段 fail-closed 抛出 `EXIT_QUALITY_GATE`（退出码 `5`）；
  - 导入前执行 R2 `test.jsonl` 双过滤（Wave 6 加固）：`_read_bounded_test_text` 限定 `MAX_TEST_SPLIT_BYTES = 50 * 1024 * 1024`（50 MiB）与严格 UTF-8 解码，逐行经 `check_json_depth(text, MAX_TRACE_DEPTH)` 与对象解析（异常均退 `EXIT_PARSE`）；复用 `audit.PromptIndex`（prompt 匹配）与 `audit.normalize_text`（`answer_exact` 答案精确匹配，要求长度 `>= audit.ANSWER_MIN_CHARS`）剔除泄漏样本；
  - 写入前创建不可变快照，遵守 `AGENTS.md §2.3 #1` 零原地覆盖原则。

### D4：Slim Streamable HTTP `/mcp`（`REQ-V20-004`）

- **模块**：`src/ftflow/api/routes_mcp.py`、`src/ftflow/api/app.py`
- **传输与鉴权契约**：
  - 仅挂载 `POST /mcp`；`GET /mcp` 明确返回 HTTP `405` 并携带 `Allow: POST` 响应头；
  - 协议版本固定 `protocolVersion: "2025-03-26"`；
  - 环境变量默认行为：`FTFLOW_MCP_ENABLED` **默认 `"1"`（默认开启 / opt-out）**，关闭须显式设 `FTFLOW_MCP_ENABLED=0`（或 `false`/`no`/`off`），**取消设置不会禁用 `/mcp`**；`FTFLOW_MCP_READ_ONLY` 默认 `"0"`（设为 `1`/`true`/`yes`/`on` 进入只读模式）；
  - 仅允许回环来源：校验 `client.host` 与唯一 `Host` 头（兼容 Starlette TestClient 的 `testclient`/`testserver` 标识）；`Origin` 缺失时放行，存在时（含空字符串、纯空白、`null`、非回环或多 `Origin` 头）一律返回 HTTP `403`（Wave 6 加固）；
  - 复用 `app.py` 的 `--token` Bearer 鉴权中间件；
  - 请求体硬顶 `<= 256 KiB`（`Content-Length` 须满足 `isascii()` 且 `isdigit()` 方作预判，流式分块超限返 HTTP `413`）；响应经统一压缩与凭据脱敏至 `<= 4096B`（`4 KB`），防止打爆外部 Agent 上下文与泄漏 secret。
- **9 个粗粒度工具（严禁暴露内部 26 个 `TOOL_REGISTRY` 工具）**：
  1. `ftflow_project_overview`
  2. `ftflow_data_audit`
  3. `ftflow_hardware_recommend`
  4. `ftflow_job_inspect`
  5. `ftflow_eval_report`
  6. `ftflow_target_status`
  7. `ftflow_plan_action`
  8. `ftflow_request_approval`
  9. `ftflow_job_stop`
- **安全边界**：
  - 所有 L3 高成本/破坏性动作仅通过 `ftflow_request_approval` 写入 `chat.db` 审批队列，绝不通过 `/mcp` 代批执行（`AGENTS.md §2.6 R4`、`§3.5 #3`）；
  - 任务停止仅走 Job 状态机（`ftflow_job_stop`，R1），并校验审批绑定与新鲜度（Wave 6 加固）：`record.kind == chat.ApprovalKind.DEPLOY`（否则 `EXIT_APPROVAL`），`payload` 精确匹配 `action="job_stop"`、`job_id`、`project`（否则 `EXIT_CONFIG`）及创建审批时写入的 `"attempts": job.attempts`（须为非 `bool` 整数且等于当前 `job.attempts`，否则 `EXIT_APPROVAL_DECIDED=32`）；时间校验 fail-closed，`record.decided_at` 缺失/空白或非法格式、以及 `job.started_at` **非空**（`str(job.started_at).strip()`）但格式非法或 `started_at > decided_at` 时均拒绝停止并退出 `EXIT_APPROVAL_DECIDED`（退出码 `32`；如排队中任务缺失/空白 `started_at` 允许放行）；
  - `ftflow_project_overview` 读取 `raw.jsonl` 行数前经 `paths.assert_no_symlink_chain` 阻断符号链接逃逸（Wave 6 加固）；
  - 涉及 `rft_grader_test` 的路径硬编码 `allow_python_sandbox=False`，杜绝远程任意代码执行。

### D5：Distill 2.0（OPD / SDFT / RULER）（`REQ-V20-005`）

- **模块**：`src/ftflow/core/distill_v2.py`、`src/ftflow/api/routes_distill.py`
- **API 路由**：
  - `POST /api/projects/{name}/distill/v2/plan`（`mode: "opd" | "sdft"`）
  - `POST /api/distill/v2/ruler/score`
- **核心契约与安全护栏**：
  - **OPD**：仅面向可控开放权重教师推理端点，明确拒绝闭源商业主机（`api.openai.com`、`api.anthropic.com`、`generativelanguage.googleapis.com`）与 URL 内嵌凭据（`user:pass@host`）；
  - **SDFT**：检测防遗忘参数，当 `replay_ratio < 0.05` 或 `kl_weight == 0` 时输出显式警告；
  - **RULER**：提供组内相对零均值优势（zero-mean advantage）、竞争排名（competition ranking）与长度惩罚（length penalty），并在 HTTP 接口层面强制禁用 `python_sandbox`（`allow_python_sandbox=False`）。

## 被否方案

- **直接把内部 `TOOL_REGISTRY` 的 26 个工具映射为 `/mcp`**：显著扩大攻击面与工具定义 token 开销，且易将内部编排原语泄漏给外部客户端；改为 9 个粗粒度安全工具并由 `FTFLOW_MCP_ENABLED` / `FTFLOW_MCP_READ_ONLY` 门控。
- **使用浮点累计 Safe-AutoResearch 预算**：浮点舍入误差可能突破上限或造成边界漂移；统一采用 `Decimal`。
- **允许 OPD 指向闭源 API 主机或允许 HTTP `ruler/score` 开启 `python_sandbox`**：前者无法获取合法的开放前缀 logprobs 且存在条款/凭据风险，后者引入远程任意代码执行面；均 fail-closed 阻断。
- **Trace 导入使用复杂回溯正则检测 PII 或静默丢弃 `[SECRET]`**：前者存在 ReDoS 阻塞风险，后者易掩盖凭据泄漏源头；改为线性时间检测器与 `detect` 模式命中 `[SECRET]` 直接退出 `EXIT_QUALITY_GATE`。

## 后果、风险与回滚

- **正面后果**：在零新增第三方依赖前提下补齐 Safe-AutoResearch 自动迭代护栏、换底座三路回归、带 PII 阻断的生产 Trace 回流、外部 Agent 可直连的精简 `/mcp` 及 Distill 2.0 规划/评分能力；全面复用 R1/R2/R4/R9 安全红线与 `fitness_check.sh` 分层约束。
- **风险与缓解**：
  1. **离线与实盘验证边界**：当前 `2026-12-29` 基线**仅无 GPU Linux VM 离线验证**；真实外部 MCP 客户端（Claude Code / Cursor）、vLLM OPD 前缀 logprobs 实测及过夜 Safe-AutoResearch GPU 闭环均未实测，已登记至 `AGENTS.md §1.3 待验证区`。
  2. **PII 检测误报与漏报**：线性检测器覆盖邮箱、手机号、身份证、Luhn 银行卡与常见密钥形态，不替代人工抽检与企业级 DLP；高敏业务须结合 `detect` 模式复核。
  3. **回环 `/mcp` 反向代理误配**：`/mcp` 校验 `client.host`/`Host`/`Origin` 为回环地址；若部署于反向代理后须严禁透传非回环公网流量并强制开启 `--token`。
- **前端入口与契约同步（Wave 6 / Wave 7）**：Web 端新增 `AdvancedLabsPanel`（`web/src/components/AdvancedLabsPanel.tsx`，默认在开发者模式内折叠展示），Wave 7 通过 `React.lazy` 对 7 个实验子面板按需代码分包，并在 **5 个工程级子面板**（`DocIngestPanel`、`TraceImportPanel`、`DistillV2Panel`、`AutoResearchPanel`、`UpgradeRegressionPanel`；不含工作区级的 `RftGraderPanel` 与 `CloudFinopsPanel`）上绑定 `key={name}`（切换工程时重置子面板状态），同时提供 roving `tabIndex` 键盘导航；同步维护 `scripts/export_openapi.py`（隔离临时目录导出确定性 OpenAPI JSON）与 `tests/test_openapi_contract.py`（复用 `build_openapi_json()`，并在 `export interface paths { ... }` 块内锚定校验 23 条关键 Wave 1–5 路由与 `web/src/lib/api.generated.ts` 同步不漂移）。
- **回滚**：五个能力模块相互解耦，无破坏性数据库迁移。`/mcp` 因 `FTFLOW_MCP_ENABLED` 默认 `"1"`，关闭须显式设置 **`FTFLOW_MCP_ENABLED=0`**（或 `false`/`no`/`off`；取消设置环境变量仍保持开启），或设 `FTFLOW_MCP_READ_ONLY=1` 即时切至只读；AutoResearch 走非破坏性回滚端点；其余 REST 路由与核心模块可独立回退。

## 验收判据（GWT）

1. **`REQ-V20-001`（Safe-AutoResearch）**：Given 合法项目与 `run_id` 符合 `^ar-[0-9a-f]{12}$`，When `propose_next_mutation` 生成的 `session.next_mutation` 含 `lora_rank` 变更或 `rounds` 触发 `Decimal` 预算上限，Then 分别在 `session.next_mutation` 标记 `requires_fresh_exp: True`（R9）或落终态 `stopped_budget`；白名单外参数、缺失 R2 审计或缺少 `confirm=true` 一律拒绝；回滚仅写 `session.json`（`status="rolled_back"`、`rolled_back_to_round`）与审计日志，不改 `project.yaml` 亦不删除历史证据。
2. **`REQ-V20-002`（Upgrade Regression）**：Given 冻结 `test.jsonl` 及三路评测快照，When 调用 `upgrade-regression/plan` 时返回 `test.jsonl` SHA-256（缺失仅 warning），When 调用 `upgrade-regression/compare` 时产出 `^upg-[0-9a-f]{12}$` 不可变 `reports/upgrade_regression/*.{json,md}` 与 5 类判决之一；传入 `expected_test_sha256` 时经 `_hash_frozen_test_only`（`MAX_TEST_SPLIT_BYTES = 50 MiB`）重算校验：若 `test.jsonl` 缺失或哈希不符必退 `EXIT_LEAK`（`11`），体积 `> 50 MiB` 退 `EXIT_PARSE`（`3`），`datasets/validated` 或 `test.jsonl` 为符号链接链退 `EXIT_CONFIG`（`2`），匹配时 `test_sha256_verified=True`（未传为 `None`）。
3. **`REQ-V20-003`（Trace Importer + PII Guard）**：Given `langfuse`/`phoenix`/`openai_jsonl`/`litellm`/`auto` 载荷，When 超过 `MAX_TRACE_BYTES` 返回 `413`，超过 `MAX_TRACE_ROWS`/`MAX_TRACE_DEPTH` 直接拒退 `EXIT_PARSE`（不截断），当 `len(conversations) >= 2` 且系统提示 `count >= 0.5 * len` 时在默认 `strip_system_prompt="repeated"` 下剔除并计入 `stripped_system_count`（不产 warning）；`pii_mode` 支持 `detect`/`redact`/`reject`（默认 `redact`），`detect` 模式命中 `[SECRET]` 导入阶段返回 `EXIT_QUALITY_GATE`；`import` 前先快照，读取 `test.jsonl` 受 `MAX_TEST_SPLIT_BYTES = 50 MiB`、严格 UTF-8 与 `check_json_depth` 约束，并通过 `audit.PromptIndex` + `audit.normalize_text` 答案精确匹配双过滤。
4. **`REQ-V20-004`（Slim Streamable HTTP `/mcp`）**：Given `FTFLOW_MCP_ENABLED` 为默认 `"1"`（显式设 `0`/`false`/`no`/`off` 时返回 `404`）且携带 Bearer `--token`，When `GET /mcp` 返回 `405`（`Allow: POST`），非回环 `client.host`/`Host` 或存在空/空白/非回环/`null`/多头 `Origin` 返回 `403`（仅缺失 `Origin` 放行），`Content-Length` 仅认 ASCII 数字且请求 `> 256 KiB` 返回 `413`；`tools/list` 精确返回 9 个粗粒度工具（零内部 26 工具泄漏），响应体 `<= 4096B` 且脱敏；`ftflow_project_overview` 阻断 `raw.jsonl` 符号链接链；L3 仅写入 `chat.db` 审批，`ftflow_job_stop` 强制校验 `record.kind == DEPLOY`（否则 `EXIT_APPROVAL`）、`action`/`job_id`/`project`（否则 `EXIT_CONFIG`）与 `"attempts": job.attempts` 精确绑定（否则 `EXIT_APPROVAL_DECIDED=32`），并对 `record.decided_at` 缺失/空白/非法格式，以及 `job.started_at` 非空（`str(job.started_at).strip()`）但非法或 `started_at > decided_at` 一律 fail-closed 退 `EXIT_APPROVAL_DECIDED`（`32`；缺失/空白 `started_at` 允许放行）；`rft_grader_test` 硬编码 `allow_python_sandbox=False`。
5. **`REQ-V20-005`（Distill 2.0）**：Given `distill/v2/plan` 请求，When `mode="opd"` 指向闭源主机或含 URL 凭据时拒绝，当 `mode="sdft"` 且 `replay_ratio < 0.05` 或 `kl_weight == 0` 时返回防遗忘警告；`distill/v2/ruler/score` 输出零均值优势、竞争排名与长度惩罚且禁止 HTTP `python_sandbox`。
