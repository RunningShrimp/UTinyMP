---
name: ftflow
description: 当外部编码智能体（Claude Code、Cursor、Codex、Antigravity）需要编排、诊断、训练、评测、蒸馏、远端派发或导出 ftflow 微调工程时激活本技能；统一通过 `uv run ftflow <subcommand> --json` 调用，遵守 L1/L2/L3 权限分级、R1–R6 安全红线与 G1–G6 独立工程契约。
license: Apache-2.0
---

# ftflow 智能体操作手册

本技能指导外部编码智能体安全、可追溯地编排 `ftflow` 微调工程平台，严禁绕过 CLI 直接拼 shell 起训或破坏在跑任务。

## 1. 调用约定与沙箱环境

统一入口：`uv run ftflow <subcommand> --json`（`--json` 放在子命令前后均可）。

若沙箱内 `~/.cache/uv` 或 `~/.local/share/uv` 不可写，先设置：

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/uv-python"
```

### JSON 输出信封

所有带 `--json` 的命令统一输出单行 JSON：

```json
{"ok": true, "code": 0, "message": "...", "hint": null, "data": {}}
```

- 以进程退出码和 `code` 字段判定成败（对照 §5 全部 21 个退出码）。
- 失败时优先读取 `hint` 作为下一步修复建议，不要盲目重试。
- 流式/交互式命令不能与 `--json` 或 `--compact` 同用：`ftflow logs <job-id> -f`、`ftflow status --watch` 与交互 REPL `ftflow chat`（不带 `send`/`list`）搭配 `--json` 或 `--compact` 会直接返回退出码 `2`。

### 上下文预算规则

- **始终传 `--json` 或 `--compact`**，只解析结构化摘要字段；`--compact`（放在子命令前后均可）自动启用 JSON 输出并将信封严格压缩至 `4 KB`（`4096` UTF-8 字节）以内，超限截断时附加 `"truncated": true` 与 `"original_bytes"`（未超限原样返回、不加 `truncated`）。
- **日志有界读取**：只用 `uv run ftflow logs <job-id> -n 50 --json`（或 `--lines <N>`，默认 `50` 行）；禁止用 `-f` 持续跟随或直接读取完整原始日志文件塞入上下文。
- **摘要优先**：单次读回优先控制在 `4 KB` 以内；先看 `ftflow status --limit 10 --json`、`ftflow show <name> --json`、`ftflow report <name> --json`（返回 `{path, lines}`）、`reports/report.md` 与 `experiments/exp-<NNN>/summary.json`，再按需读取少量日志尾部。

## 2. 安全红线（必须严格遵守）

| 规则 | 约束 | 违规后果 / 检查方式 |
| --- | --- | --- |
| **R1** | 禁止使用 `kill`、`pkill`、`podman stop`、`docker stop` 等方式强杀或重启在跑的任务/容器。需要终止任务时，一律走 Job 状态机执行 `ftflow stop <job-id>`（SIGTERM → `--grace` 宽限 → SIGKILL）；`failed` 仅人工 `ftflow retry <job-id>` 回 `queued`；`lost` 仍算占用，重连后用 `ftflow target collect <alias> <job-id>` 补收并落终态。 | 破坏 checkpoint 与状态一致性；停任务前核对 `ftflow status --json` |
| **R2** | 禁止修改评测集或把评测集混入训练集。训练、评测与交付前必须执行 `ftflow audit <name> --json`，发现逐字重叠或缺分片立即阻断。 | 退出码 `11`（fail-closed）；不得跳过 |
| **R3** | 禁止绕过 `ftflow` 直接拼接训练 shell 命令（如 `llamafactory-cli`、`python train.py`、`nohup ...`）。全部构建、训练、评测、蒸馏与导出必须经 `uv run ftflow` 触发。 | 丢失锁、指纹、`cmd.json` 与诊断证据 |
| **R4** | 命中 L3 高成本、破坏性或改环境动作前，必须立即停止并向用户报告计划、成本/影响范围与等价 CLI，获得明确批准后才可加 `--yes` 或 `--approve` 执行；非交互环境禁止自行补 `--yes`。 | 未审批退出码 `6` |
| **R6** | 同 GPU 训练独占串行（`flock` 锁保护），本机 MPS 不占远端锁。冲突时立即停止并报告在跑/未回收任务，禁止删锁文件或并发起第二个 GPU 任务。 | 退出码 `17`（含 `lost` 任务） |

### G1–G6 独立生成工程契约

生成工程（`projects/<name>/`）与 `ftflow export` 产物必须通过 `uv run ftflow verify <name> --standalone --json`（失败退出码 `12`）：

- **G1**：生成工程代码不 `import ftflow`。
- **G2**：`README.md` 整行包含三条可直接运行的命令（`pip install -r requirements.txt`、`python build_data.py`、`bash launch.sh --dry-run`），干净 venv 可跑通。若工程含 `launch.py`，`README.md` 另须整行包含 `python launch.py --dry-run`。
- **G3**：运行依赖路径全部相对工程根，无绝对路径硬编码。
- **G4**：引擎与依赖版本钉死（`requirements.txt` 分段钉死含 PEP 508 条件标记、`ftflow.lock` 与当前平台/引擎一致、配方可解析）。
- **G5**：移走平台目录后仍可运行（隔离副本内执行 `build_data.py` 退出码 `0` 或缺数据时 `4`）。
- **G6**：生成物不含 `agent`（`project.yaml` 无 `agent` 段，无 `proposals/` 与 `experiments/agent/`；提案/审计/快照仅落 workspace 的 `agent/` 目录）。

## 3. 命令权限分级（L1 / L2 / L3）

### L1：只读诊断检查（可自动执行）

> 以下诊断命令不改动 Spec、数据集或任务状态；其中 `report`/`audit`/`select` 会刷新 `reports/` 或 `state/recommend/` 下的派生报告/推荐缓存文件。

| 命令 | 用途 |
| --- | --- |
| `ftflow list --json` / `ftflow project list --json` | 列出 workspace 内工程与状态 |
| `ftflow project show <name> --json` | 查看单工程 Spec、数据版本、锁漂移与磁盘 |
| `ftflow validate [<name>] --json` | 校验 `project.yaml` |
| `ftflow show <name> [--plan] --json` | 查看工程概览或编译后的步骤 DAG 与缓存键 |
| `ftflow select <name> [--target <alias>] --json` | 硬件感知选型预览（不加 `--apply`） |
| `ftflow verify [<name>] [--standalone] --json` | 验收 G1–G6 独立工程契约（不改文件） |
| `ftflow audit <name> --json` | 训练集与评测集重叠审计（R2，失败退 `11`） |
| `ftflow report <name> --json` | 渲染 `reports/report.md`，`--json` 返回 `{path, lines}`（不含正文） |
| `ftflow status [--limit N] --json` | 查看最近任务（含 `lost` 与 metrics） |
| `ftflow logs <job-id> -n 50 --json` | 有界读取任务日志尾部（不可与 `-f` 同用） |
| `ftflow daemon status --json` | 查看常驻 supervisor 与托管任务 |
| `ftflow doctor [--target <alias>] --json` | 环境体检（不带 `--fix`） |
| `ftflow train <name> --preflight --json` | 起跑前预检（不起跑） |
| `ftflow up <name> --dry-run --json` | 一键编排零副作用计划预览 |
| `ftflow model export <name> --dry-run --json` | 权重导出计划与命令预览 |
| `ftflow distill plan <name> --json` | 蒸馏成本估算（不发请求） |
| `ftflow distill status <name> --json` / `ftflow distill report <name> --json` | 查看蒸馏进度与报告 |
| `ftflow target list --json` / `ftflow target plan <alias> --json` / `ftflow target status <alias> --json` | 查询远端目标、计划与 agent 状态 |
| `ftflow target test <alias> --json` | SSH 探测（不带 `--accept-new-host-key`） |
| `ftflow sweep <name> --report <key> --json` | 只读打印已有 sweep 报告 |
| `ftflow chat list [--limit N] --json` | 列出最近对话会话 |

### L2：可逆写操作（自动或确认后执行，留 diff / 快照 / 审计）

- **工程与数据**：`ftflow init`、`ftflow new`、`ftflow import <name> --source <file>`、`ftflow data profile <name>`、`ftflow pull <name> --model`、`ftflow run <name> [--detach] [--container]`、`ftflow select <name> --apply`、`ftflow regenerate <name>`（只写 `.ftflow-new`，不静默覆盖）、`ftflow save <name> -m "<msg>"`。
- **提案与归档**：`ftflow agent data <name> --dry-run|--plan|--collect`（无 `--approve`）、`ftflow agent apply <name> <proposal> --yes`（需先展示 diff 并确认）、`ftflow archive <name> --yes` / `ftflow project archive <name> --yes` / `ftflow project unarchive <name>` / `ftflow project restore <name> <tag> --yes`（涉及确认提示，非交互执行前须让用户核对 diff）。
- **本机执行与运维**：`ftflow train <name> [--method full|lora|qlora] [--detach] [--allow-cpu]`（本机小规模/冒烟；正式高成本训练按 L3 处理）、`ftflow up <name> [--eval]`（仅本机）、`ftflow eval <name> [--detach] [--adapter <dir>]`、`ftflow serve <name> [--port 8000] [--detach]`、`ftflow sweep <name> [--models ...] [--recipes ...]`、`ftflow daemon start`、`ftflow daemon stop`（不动在跑任务）、`ftflow retry <job-id>`、`ftflow stop <job-id> [--grace 10]`（确认无误后经状态机停任务）、`ftflow image build [<name>]`、`ftflow web [--host 127.0.0.1] [--port 8000] [--open] [--app]`（默认 `8000`，配合 `web/` dev 代理时传 `--port 8010`；`--app` 优先独立窗口打开 Edge/Chrome 并回退默认浏览器，`--open` 打开默认浏览器，二者仅限本机回环地址）、`ftflow chat [--cid <id>]` / `ftflow chat send`。
- **导出与打包**：`ftflow distill run <name> --fixture <file>`（离线回放，无付费请求）、`ftflow distill build <name> [--version v001] [--to-training]`、`ftflow model export <name> --format merged|gguf|ollama`（默认落 `artifacts/exports/`，拒写未 `.gitignore` 路径，不加 `--register`）、`ftflow export <name> --to <dir>`。
- **远端登记与回收**：`ftflow target add <alias> --host <ip> --user <user>`、`ftflow target deploy <alias>` / `ftflow deploy <alias>`（不带 `--accept-new-host-key`）、`ftflow target collect <alias> <job-id>`。

### L3：高成本 / 破坏性 / 改环境（R4 强制人工审批门）

执行前**必须停止并向用户确认**（附成本估算、影响范围、回滚路径），获批后才能加 `--yes` / `--approve`：

| 类别 | 对应命令 / 操作 | 审批要点 |
| --- | --- | --- |
| 删除数据、工程或目标 | `ftflow target remove <alias>`、清理 `datasets/`/`artifacts/`、`ftflow regenerate <name> --accept-new <FILE> --yes` | 列出精确路径与丢弃内容 |
| 付费批量蒸馏 | `ftflow distill run <name>`（无 `--fixture`；无预算上限需 `--approve`） | 先跑 `ftflow distill plan` 报告预估 token 与费用 |
| 大体积/付费数据收集 | `ftflow agent data <name> --collect --approve` | 单次 >2 GB 或付费来源会退 `6` |
| 高成本云端 GPU 训练 | `ftflow train <name> --target <alias>`、`ftflow up <name> --target <alias> --yes` | 报告目标机、卡型、时长估算与方法 |
| 发布模型 / 改本机服务 | `ftflow model export <name> --format ollama --register`、发布权重至外部平台 | 确认模型名、量化档位与目标位置 |
| 改环境 / 新依赖 / 破契约 | `ftflow doctor --fix --yes`、安装新依赖、修改共享契约 | 先不带 `--fix` 体检并列出变更项 |
| 首次确认远端主机指纹 | `ftflow target test <alias> --accept-new-host-key`、`ftflow deploy <alias> --accept-new-host-key` | 展示指纹给用户核对；若**指纹变更**（退 `18`）严禁重试 |

## 4. 三个端到端标准剧本

### 剧本 1：本机 SFT 闭环

```bash
uv run ftflow new demo --goal "客服问答" --data raw.jsonl --json
uv run ftflow validate demo --json
uv run ftflow run demo --json
uv run ftflow audit demo --json                  # R2 门禁：非 0 / 退 11 立即停止
uv run ftflow select demo --json                 # 查看推荐卡，确认后加 --apply
uv run ftflow select demo --apply --json
uv run ftflow train demo --preflight --json      # 先预检，通过后再起训
uv run ftflow train demo --json                  # 无 GPU 仅冒烟时显式加 --allow-cpu
uv run ftflow eval demo --json
uv run ftflow report demo --json
```

### 剧本 2：远端云卡 GPU 训练闭环

```bash
uv run ftflow target add gpu-01 --host 10.0.0.5 --user rs --json
uv run ftflow target test gpu-01 --json          # 首次退 18 时向用户展示指纹
# 用户核对无误后再执行：
uv run ftflow target test gpu-01 --accept-new-host-key --json
uv run ftflow target deploy gpu-01 --json
# L3/R4：先向用户报告云卡成本与配置并获批，再执行远端派发：
uv run ftflow train demo --target gpu-01 --detach --json
uv run ftflow status --limit 10 --json
uv run ftflow logs <job-id> -n 50 --json         # 有界读取末尾 50 行
uv run ftflow target collect gpu-01 <job-id> --json
```

若失联超过 60 秒任务标为 `lost`（退出码 `13`），**严禁重起第二个任务**；先查 `uv run ftflow target status gpu-01 --json`，恢复后执行 `target collect` 补收并落终态。

### 剧本 3：模型导出与独立交付闭环

```bash
# 1) 权重导出（先 dry-run 预览，再执行）
uv run ftflow model export demo --format merged --dry-run --json
uv run ftflow model export demo --format merged --json
uv run ftflow model export demo --format gguf --quant q4_k_m --json
uv run ftflow model export demo --format ollama --quant q4_k_m --ollama-name demo-ft --json
# 注：加 --register 会调用本机 ollama create，属 L3 改环境动作，需先获用户批准。
# 缺 llama.cpp 工具链会退 10，不得自行下载未钉版本的二进制。

# 2) 独立工程代码骨架导出（不含数据集与权重）与 G1–G6 验收
uv run ftflow export demo --to ./deliverable --json
uv run ftflow verify demo --standalone --json    # 失败退 12
```

## 5. 全部 21 个退出码速查表

真源：`src/ftflow/core/errors.py`（`ALL_EXIT_CODES`）与 ADR-0021。

| 退出码 | 常量名 | 语义 | 智能体处理动作 |
| --- | --- | --- | --- |
| 0 | `EXIT_OK` | 成功 | 读取 `data` 继续下一步 |
| 2 | `EXIT_CONFIG` | 配置、参数或 Spec 校验错误 | 检查 `hint` 与 `project.yaml`，如 `--json` 不可与 `-f`/`--watch` 同用 |
| 3 | `EXIT_PARSE` | 数据或审计解析失败 | 检查输入文件格式/编码与行级报错 |
| 4 | `EXIT_SOURCE` | 数据或模型来源不可达 | 核对路径、网络或镜像配置后报告用户 |
| 5 | `EXIT_QUALITY_GATE` | 数据质量门未过 | 读取质量报告与阈值，停止进入训练 |
| 6 | `EXIT_APPROVAL` | 需要人工审批（R4） | 停止并向用户展示计划、成本/影响范围，获批后再加 `--yes`/`--approve` |
| 7 | `EXIT_RECOVERY` | 恢复或续训兼容性错误 | 不改超参硬续训；报告差异等人工决策 |
| 8 | `EXIT_EXPORT` | 导出失败（含目标目录非空） | 更换新导出目录或版本后缀，禁止强行覆盖 |
| 9 | `EXIT_RUNTIME` | 内部或运行失败（含 OOM） | 读有界日志与 `error.json` 诊断，不盲目重跑 |
| 10 | `EXIT_PREFLIGHT` | 起跑、部署或导出工具预检不过 | 按 `hint` 或 `checks[]` 补齐缺失依赖/工具/硬件条件 |
| 11 | `EXIT_LEAK` | 评测集泄漏或缺分片（R2） | 立即阻断，禁止修改评测集；报告重叠证据 |
| 12 | `EXIT_VERIFY` | 生成物契约 G1–G6 破坏 | 修复违反项后重跑 `ftflow verify --standalone --json` |
| 13 | `EXIT_REMOTE_UNREACHABLE` | 远端主机不可达 | 若任务已标 `lost`，保留现场待恢复后 `target collect` |
| 14 | `EXIT_BUDGET` | 蒸馏预算超限 | 报告当前花费与上限，暂停调用等用户调整预算 |
| 15 | `EXIT_TEACHER` | 教师 API 调用失败 | 检查限流/鉴权/网络，可用 `--fixture` 做离线验证 |
| 16 | `EXIT_CONTAINER` | 容器运行时不可用 | 运行 `ftflow doctor --json` 核查 Podman/Docker 状态 |
| 17 | `EXIT_CONCURRENT` | 同工程或同 GPU 并发冲突（R6） | 查看 `ftflow status --json` 等待或补收在跑/`lost` 任务 |
| 18 | `EXIT_FINGERPRINT` | 主机指纹未确认/已变更，或 agent 代码指纹不符 | 未确认先展示指纹获批；**已变更严禁重试**；agent 过期先 `target deploy` |
| 30 | `EXIT_CONVERSATION_NOT_FOUND` | 会话或审批不存在（会话域） | 用 `ftflow chat list --json` 核对会话 ID |
| 31 | `EXIT_INVALID_STATE` | 会话状态不允许该动作（会话域） | 核对当前会话状态机阶段，不重复触发终态转换 |
| 32 | `EXIT_APPROVAL_DECIDED` | 审批已决策或已过期（会话域） | 刷新会话状态，按需发起新审批 |

## 6. 可选 Streamable HTTP `/mcp` 与 v2.0 HTTP API（ADR-0036）

> 当前状态（2026-12-29）：v2.0 能力与 Wave 6/7 加固仅在无 GPU Linux VM 完成离线验证；真实外部 MCP 客户端联调、vLLM OPD 前缀 logprobs 与过夜 Safe-AutoResearch GPU 闭环见 `AGENTS.md §1.3`。Web 端 `AdvancedLabsPanel`（`web/src/components/AdvancedLabsPanel.tsx`）默认在开发者模式内折叠展示，Wave 7/8 已通过 `React.lazy` 对 8 个懒加载子面板（含 ROI 测算与 `LabErrorBoundary`）按需代码分包、在 5 个工程级子面板绑定 `key={name}` 并支持 roving `tabIndex` 键盘导航；OpenAPI 契约通过 `scripts/export_openapi.py` 导出并由 `tests/test_openapi_contract.py` 在 `export interface paths` 块内锚定校验与 `web/src/lib/api.generated.ts` 同步。

### 6.1 精简 Streamable HTTP `/mcp`

除 CLI `--json`/`--compact` 外，控制面提供可选的 `POST /mcp`（`protocolVersion: "2025-03-26"`）：

- **开关与鉴权**：`FTFLOW_MCP_ENABLED` **默认 `"1"`（默认开启）**，关闭须显式设 `FTFLOW_MCP_ENABLED=0`（或 `false`/`no`/`off`；取消设置不会关闭 `/mcp`）；`FTFLOW_MCP_READ_ONLY` 默认 `"0"`（设为 `1`/`true`/`yes`/`on` 切至只读模式）；复用 `--token` Bearer 鉴权中间件。
- **传输与隔离边界**：`GET /mcp` 返回 `405`（`Allow: POST`）；仅接受回环 `client.host` 与唯一 `Host` 头（兼容 TestClient 的 `testclient`/`testserver`）；仅缺失 `Origin` 时放行，存在空/空白、非回环、`null` 或多 `Origin` 头均返回 `403`；`Content-Length` 仅认 ASCII 数字（`isascii()`）且请求体上限 `256 KiB`（超限 `413`）；响应体统一压缩并脱敏至 `<= 4096B`（`4 KB`）。
- **仅暴露 9 个粗粒度工具**（不暴露 `src/ftflow/agent/tools.py` 内部 26 个 `TOOL_REGISTRY` 工具）：`ftflow_project_overview`、`ftflow_data_audit`、`ftflow_hardware_recommend`、`ftflow_job_inspect`、`ftflow_eval_report`、`ftflow_target_status`、`ftflow_plan_action`、`ftflow_request_approval`、`ftflow_job_stop`。
- **安全红线**：`ftflow_project_overview` 读取 `raw.jsonl` 前校验无符号链接链；L3 高成本/破坏性动作仅通过 `ftflow_request_approval` 写入 `chat.db` 审批队列，不代批执行（R4）；停止任务只走 `ftflow_job_stop`（R1），校验 `record.kind == DEPLOY`（否则 `EXIT_APPROVAL`）、`action`/`job_id`/`project`（否则 `EXIT_CONFIG`）与 `"attempts": job.attempts`（非 `bool` 整数且匹配当前 `job.attempts`，否则 `EXIT_APPROVAL_DECIDED=32`）精确绑定；`record.decided_at` 缺失/空白或非法格式，以及 `job.started_at` **非空**（`str(job.started_at).strip()`）但非法或 `started_at > decided_at` 时一律 fail-closed 退 `EXIT_APPROVAL_DECIDED`（`32`；缺失/空白 `started_at` 如排队任务允许放行）；`rft_grader_test` 硬编码 `allow_python_sandbox=False`。

### 6.2 v2.0 新增 HTTP API 与护栏

| 能力域 | 路由前缀 / 端点 | 关键护栏（R1 / R2 / R4 / R9） |
| --- | --- | --- |
| **Safe-AutoResearch** | `POST /api/projects/{name}/autoresearch/plan`、`GET/POST /api/projects/{name}/autoresearch`、`GET /api/projects/{name}/autoresearch/{run_id}`、`POST .../rounds`、`POST .../rollback` | `run_id` 须匹配 `^ar-[0-9a-f]{12}$`；`Decimal` 预算硬顶（`stopped_budget`/`stopped_converged`）；变异仅限 7 项白名单；`propose_next_mutation` 在 `session.next_mutation` 改 `lora_rank` 时标 `requires_fresh_exp: True`（R9）；R2 审计 fail-closed；写操作需 `confirm=true`（R4）；回滚仅在 `session.json` 标记 `status="rolled_back"`、`rolled_back_to_round` 并写审计，不改 `project.yaml` 亦不删历史证据。 |
| **换底座回归测试** | `POST /api/projects/{name}/upgrade-regression/plan`、`POST .../compare`、`GET /api/projects/{name}/upgrade-regression`、`GET .../{report_id}` | `report_id` 须匹配 `^upg-[0-9a-f]{12}$`；输出 5 类判决并不可变落盘 `reports/upgrade_regression/*.{json,md}`；`plan` 计算并返回 `datasets/validated/test.jsonl` SHA-256（缺失仅 warning）；`compare` 支持可选 `expected_test_sha256`（64 位十六进制），传入时经 `_hash_frozen_test_only`（`MAX_TEST_SPLIT_BYTES = 50 MiB`）重算 `test.jsonl` SHA-256：缺失或不匹配退 `EXIT_LEAK`（`11`），体积 `> 50 MiB` 退 `EXIT_PARSE`（`3`），`datasets/validated` 或 `test.jsonl` 命中符号链接链退 `EXIT_CONFIG`（`2`），报告记录 `test_sha256_verified`（校验通过为 `True`，未传为 `None`）。 |
| **Trace 导入与 PII 脱敏** | `POST /api/projects/{name}/data/traces/parse`、`POST .../import` | 支持 `langfuse`/`phoenix`/`openai_jsonl`/`litellm`/`auto`；限 `20 MiB`（413），超过 `20_000` 行或深度 `32` 拒退 `EXIT_PARSE`（不截断）；默认 `strip_system_prompt="repeated"` 对 `len>=2` 且出现比例 `>= 0.5` 的系统提示自动剔除（`stripped_system_count`）；线性 PII（`[EMAIL]`/`[CN_PHONE]`/`[CN_ID]`/Luhn `[CARD]`/`[SECRET]`），`pii_mode` 支持 `detect`/`redact`/`reject`（默认 `redact`），`detect` 命中 `[SECRET]` 导入退 `EXIT_QUALITY_GATE`（`5`）；导入前读取 `test.jsonl` 限 `MAX_TEST_SPLIT_BYTES = 50 MiB`、严格 UTF-8 与 `check_json_depth`，经 `audit.PromptIndex` + `audit.normalize_text` 答案精确匹配双过滤并建不可变快照。 |
| **Distill 2.0（OPD/SDFT/RULER）** | `POST /api/projects/{name}/distill/v2/plan`（`mode: "opd" \| "sdft"`）、`POST /api/distill/v2/ruler/score` | OPD 拒闭源主机与 URL 凭据；SDFT 在 `replay_ratio < 0.05` 或 `kl_weight == 0` 时警告遗忘风险；RULER 输出组内零均值优势/竞争排名/长度惩罚且 HTTP 端禁用 `python_sandbox`。 |

### 6.3 Coding Agent `--compact` CLI 速查（M4-A / M5 / v2.0）

全部命令继承 `--json` 与 `--compact`（输出严格 `<= 4096` UTF-8 字节），严守 L1/L2 边界（零云卡开机、零直启训练、RFT 硬禁 `python_sandbox`）；本地 JSON 输入限 `2 MiB` 且拒符号链接。

| 级别 | 命令与精确选项 | 说明与护栏 |
| --- | --- | --- |
| L1 | `ftflow roi --monthly-requests <N> --avg-input-tokens <N> --avg-output-tokens <N> [--currency CNY\|USD] [--api-preset default\|frontier\|fast] [--api-input-per-1m <D>] [--api-output-per-1m <D>] [--deploy-mode local_ollama\|cloud_gpu] [--monthly-infra-cost <D>] [--one-time-train-cost <D>] [--task-type dynamic_knowledge_qa\|distill_small_model\|structured_tool_use\|domain_style_ocr\|other] --compact` | Decimal 微调 ROI 与回本周期测算 |
| L1 | `ftflow rft presets --compact` | 列出内置评分器预设 |
| L1 | `ftflow rft test [--preset <name>\|--spec <json>] --samples <json> --compact` | 离线批量试跑（硬禁 `python_sandbox`） |
| L1 | `ftflow ingest engines --compact` | 探测本机 `docling`/`mineru`/builtin 解析器 |
| L1/L2 | `ftflow ingest doc <name> --file <path> [--engine auto\|builtin\|docling\|mineru] [--max-chunk-chars <N>] [--overlap-chars <N>] [--instruction-prefix <text>] [--write] --compact` | 默认干跑预览切块；加 `--write`（L2）备份后写入 `distill/tasks/seeds.jsonl` |
| L1 | `ftflow traces parse <name> --file <path> [--format auto\|langfuse\|phoenix\|openai_jsonl\|litellm] [--strip-system-prompt none\|repeated\|all] [--pii-mode detect\|redact\|reject] [--max-rows <N>] --compact` | 零写入预览与线性 PII 检测；超 `--max-rows` fail-closed 退 `3` |
| L2 | `ftflow traces import <name> --file <path> [--format auto\|langfuse\|phoenix\|openai_jsonl\|litellm] [--strip-system-prompt none\|repeated\|all] [--pii-mode detect\|redact\|reject] [--rebuild] --compact` | `detect` 命中 `[SECRET]` 退 `5`；R2 过滤冻结 `test.jsonl` 重叠并留快照写入 `raw.jsonl` |
| L1 | `ftflow autoresearch plan <name> --budget-cap <F> [--currency CNY\|USD] [--max-rounds <N>] [--cost-per-round <F>] [--max-no-improve <N>] [--metric eval_loss\|char_f1\|grpo_reward\|judge_win_rate] [--target-value <F>] [--min-delta <F>] [--no-failure-synth] --compact` | 只读预演 Decimal 预算硬顶与失败聚类 |
| L1 | `ftflow autoresearch status <name> [--run-id <id>] [--limit <N>] --compact` | 查看 AutoResearch 会话账本 |
| L1 | `ftflow upgrade plan <name> --new-model <M> [--source modelscope\|hf\|local] [--dataset-version <V>] [--target <alias>] --compact` | 只读生成换代规划与冻结 `test.jsonl` SHA-256 |
| L1/L2 | `ftflow upgrade compare <name> --old-eval <json> --new-base-eval <json> [--new-ft-eval <json>] [--metric char_f1\|loss\|ppl\|pass_rate] [--min-gain <F>] [--max-regression-rate <F>] [--expected-test-sha256 <H>] [--no-save] --compact` | 默认保存不可变报告；`--no-save` 干跑；哈希缺失或不匹配退 `11`（超 50 MiB 退 3、软链退 2） |
| L1 | `ftflow distill-v2 plan <name> --mode opd\|sdft [--teacher <M>] [--teacher-endpoint <url>] [--student <M>] [--sample-count <N>] [--max-seq-len <N>] [--kl-direction reverse_kl\|forward_kl\|jsd] [--top-k-logprobs <N>] [--temperature <F>] [--replay-ratio <F>] [--ema-decay <F>] [--kl-weight <F>] --compact` | 零网络干跑规划（OPD 拒闭源主机与 URL 凭据） |
| L1 | `ftflow distill-v2 ruler --prompt <text> --candidates <json> --criterion <text> [--reference <text>] [--length-penalty <F>] --compact` | 确定性 RULER 组内评分（`--criterion` 可重复且至少 1 条） |
| L1 | `ftflow cloud providers --compact` | 列出云 GPU 供应商与配置状态（不回显密钥） |
| L1 | `ftflow cloud offers --provider <runpod\|autodl\|vastai> [--gpu <kw>] [--min-vram-gb <F>] [--min-reliability <F>] [--max-price-per-hour <D>] --compact` | 查询市场报价 |
| L1 | `ftflow cloud plan --provider <runpod\|autodl\|vastai> --offer-id <id> [--gpu <name>] --price-per-hour <D> --currency USD\|CNY [--runtime-minutes <N>] [--disk-gb <N>] [--network-volume-gb <N>] [--idle-minutes <N>] --compact` | 干跑估算云卡费用与自动停机策略（禁开机） |
