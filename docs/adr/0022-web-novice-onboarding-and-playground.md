REQ: REQ-UX-001, REQ-UX-002

# ADR-0022 面向零代码小白的 Web 新建/上传引导与在线试聊 Playground

- 状态：已接受（2026-12-03）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/api/app.py`（项目创建、数据上传/映射、`eval`/`playground` 路由）、`src/ftflow/core/importer.py`（上传预览与显式列映射）、`src/ftflow/core/locks.py`（Playground GPU 锁协调）、`templates/project/serve/app.py.tpl`（单进程 base/adapter 切换开关）、`web/src/`（新建向导、拖拽上传、Playground 对比页）
- 相关：ADR-0001（单体 + 子进程）、ADR-0003（生成物契约 G1–G5）、AGENTS §2.3（数据不丢）、§2.4（信任边界校验）、§2.6 R1/R2/R6、§3.2 #2（三入口同一执行逻辑）

## 背景

在阶段二落地「简洁模式 + 4 步微调主线」后，画像 A（零代码业务用户 / 初学者）仍无法在不打开终端的前提下走通一次完整微调闭环，存在四处断点：

1. **创建断点**：Web 端只能浏览已有工程，创建工程必须先在终端跑 `ftflow new <name>`。
2. **数据断点**：无法在浏览器中拖拽本地 `.jsonl`/`.json`/`.csv` 文件并交互指定「哪一列是提问、哪一列是回答」，仍需手敲 `ftflow import --source <path>`。
3. **串联断点**：简洁模式下用户仍需手动逐个点击「应用推荐 → 构建数据 → 运行审计 → 开始训练」，缺少带状态回显的一键串联引导。
4. **验证断点**：`ftflow eval` 与 `ftflow serve` 尚未暴露为控制面 HTTP API；即便看完静态 `evaluation.json`，用户也无法像聊天产品一样输入任意业务问题、同屏对比「微调前（基座）」与「微调后（adapter）」的真实回答。

## 决策

### 1. Web 端新建项目：`POST /api/projects`

- **单一执行路径（AGENTS §3.2 #2）**：路由体不复制骨架生成代码，直接校验参数后调用与 `ftflow new` 相同的 `core/generator` 逻辑，并在生成目录完成 `git init`（R12）。
- **请求与校验**：
  - 请求头必填 `Idempotency-Key`（scope=`project:create:{name}`）。
  - 请求体：`{ "name": str, "goal": str | None, "base_model": str | None, "task": "sft" = "sft", "method": "lora" | "qlora" | "full" = "qlora" }`。
  - `name` 复用 `workspace.PROJECT_NAME_PATTERN`（`^[a-z][a-z0-9-]{1,38}$`），已存在返回 409；其余参数非法返回 422（RFC 9457）。
- **响应**：201 返回 `ProjectDetail` + 等价 CLI `ftflow new <name>`；前端创建成功后自动选中该工程并进入第 1 步。

### 2. 拖拽文件上传与字段映射（两阶段，复用 `core/importer.py`）

上传与落库拆为「上传预览」和「确认导入」两步，确保上传未确认前绝不触碰 `datasets/source/raw.jsonl`（AGENTS §2.3 #1）：

1. **阶段 A：`POST /api/projects/{name}/data/upload`（零新依赖原始流上传）**
   - 接收 `Content-Type: application/octet-stream` 原始二进制流 + `X-Filename` 请求头（避免引入 `python-multipart` 外部依赖，严守 AGENTS §2.1 #4 / §2.6 R4），经 `request.stream()` 分块写盘实时卡 100 MiB 上限，落盘到工作区隔离暂存区 `agent/uploads/{name}/{upload_id}/source.<ext>`（不进工程目录、不入 git）。
   - 调用 `core/importer.preview_upload` 解析前 20 行并返回：`{ upload_id, filename, format, detected_format, size_bytes, columns: [str], suggested_mapping: { prompt, response, system }, preview_rows: [dict], warnings: [str], sample_count }`（自动映射复用 `importer.ALIASES`）。
2. **阶段 B：`POST /api/projects/{name}/data/import`（JSON + `Idempotency-Key`）**
   - 请求体：`{ upload_id: str, format?: "jsonl" | "json" | "csv", mapping: { prompt: str, response: str, system?: str } }`。
   - 调用 `core/importer.run_import`（新增可选 `mapping` 参数），按既有不可变快照机制将旧 `raw.jsonl` 归档为 `vNNN`、写入新 `raw.jsonl`、`sources.lock` 与 `import.json`，随后清理该次暂存文件。

**安全与信任边界（AGENTS §2.4）**：

| 风险面 | 强制防线 | 违规响应 |
| --- | --- | --- |
| 超大文件 / 内存打爆 | 流式分块写盘并实时累加字节数，默认上限 **100 MiB**（可经 workspace 配置下调，不可取消上限），超限立即删除半截文件并中断读取 | 413 Payload Too Large |
| 路径穿越 | 丢弃客户端文件名目录段，仅白名单校验扩展名（`.jsonl` / `.json` / `.csv`），服务端以 `upl-<hex12>` 生成目录名，落盘前断言 `resolved.is_relative_to(upload_root)` | 400 / 422 |
| 格式伪造 / 二进制注入 | 检查空字节（`\x00`）与 UTF-8 合法性；JSON 单行/顶层设长度与深度上限，拒绝解压炸弹与非文本载荷 | 422（码 3） |
| 暂存堆积 | 超过 24 小时未确认的 `agent/uploads/` 目录在下次上传或 daemon 周期清理 | — |

### 3. Web 一键微调串联（透明编排，不黑盒）

- 在简洁模式下提供「一键按推荐执行」向导条，后端不新建隐藏宏接口，由前端状态机按序驱动既有确定性 API：
  1. `POST /api/projects/{name}/recommend/apply`（写入推荐超参）
  2. `POST /api/projects/{name}/runs` `{kind: "data.build"}` → 轮询 `GET /jobs` 至 `succeeded`
  3. `POST /api/projects/{name}/audits` `{require_splits: true}`（R2 fail-closed 阻断，不通过即停）
  4. `POST /api/projects/{name}/runs` `{kind: "train"}`（或选中远端目标时 `POST /api/projects/{name}/deploy`）
- 任一步失败或需审批（码 6 / 11 / 17）即暂停在该步骤，展示 Problem Details `detail` 与 `hint`；每个阶段产物均按标准契约落盘，用户可随时切回「开发者模式」检查每一步的 `Job` 与等价 CLI。

### 4. 开放 `eval` / `serve` API 与在线试聊 Playground（含 R6 显存锁协调）

- **评测接口**：
  - `POST /api/projects/{name}/eval`（202，带 `Idempotency-Key`，请求体 `{ adapter?: str }`）：复用 `runner.describe_eval` + `supervisor.service.start_detached`，执行前与 CLI `ftflow eval` 保持一致——先做 R2 泄漏审计（缺分片或重叠返回 409 码 11）；完成后前端自动刷新 `DataReports` 指标表与同题问答对比表。
- **在线试聊 Playground 接口**：
  - `POST /api/projects/{name}/playground/start`（202，幂等）：以独立托管子进程启动生成工程的 `serve/app.py`（仅绑 `127.0.0.1` 随机空闲端口，记录于 JobStore，**平台不直接 import torch/peft，严守 G1 与 ADR-0001**）。
  - `GET /api/projects/{name}/playground/status`：返回 `{ running, job_id, model, adapter_path, device, idle_timeout_s }`。
  - `POST /api/projects/{name}/playground/compare`（请求体 `{ messages, max_tokens, temperature }`）：由控制面反代至本地 `serve/app.py`，避免浏览器跨域直连子进程端口与绕过 Bearer 鉴权。
  - `POST /api/projects/{name}/playground/stop`：显式优雅停止试聊进程并释放显存。
- **单进程双路对比优化（显存减半）**：
  - 在 `templates/project/serve/app.py.tpl` 的 `ChatRequest` 增加可选字段 `use_adapter: bool = True`：当 `use_adapter=false` 且当前已加载 `PeftModel` 时，通过 `with model.disable_adapter():` 直接走基座前向推理，同一份基座权重同时支持「基座回答」与「微调后回答」对比，避免单卡加载两份模型导致 OOM。
- **R6 显存锁协调与生命周期护栏**：
  1. **起试聊先拿锁**：在 Linux + NVIDIA 机器上，`playground/start` 启动子进程前必须经 `core/locks.py` 申请工程锁与对应 GPU 锁（`gpu:<id>`），fd 交给 `serve` 子进程继承（进程退出内核自动释放）。若已有 `train`/`eval` 在跑，直接返回 **409（码 17）**，提示「训练或评测进行中，请完成后再试聊」。
  2. **起训练不静默杀试聊（R1 + R6）**：当 Playground 占着 GPU 时用户发起训练，训练接口按 R6 返回 409（码 17，附 `hint: "当前试聊服务占用显存，请先点击停止试聊"`），前端提供显式确认按钮先调 `/playground/stop` 再重试训练，绝不后台静默 kill。
  3. **空闲自动回收**：`serve/app.py` 托管启动时支持 `--idle-timeout 900`（默认 15 分钟无请求自动退出），防止用户关掉浏览器标签后显存长期被占。
  4. **本机 MPS 豁免口径**：沿用 AGENTS §2.6 R6，本机 macOS MPS 冒烟只持本机工程锁，不占用远端训练机 GPU 锁。

### 被否方案

- **在控制面进程内直接加载 PyTorch/Transformers 做试聊**：违背 ADR-0001（控制面零重依赖、轻量可控）与 G1（生成物独立运行），且 OOM 会连带拖垮整个 `ftflow web` 控制面。
- **允许前端把上传文件内容直接放进 JSON body 提交**：Base64 膨胀 33% 且一次性读入内存，100 MiB 文件即可能把浏览器与 FastAPI worker 内存打爆；`application/octet-stream` 经 `request.stream()` 分块写盘更安全。
- **采用 `multipart/form-data` 上传**：FastAPI 解析表单文件需新增外部依赖 `python-multipart`（触碰 AGENTS §2.1 #4 / §2.6 R4），且多一层表单边界解析开销；改为 `Content-Type: application/octet-stream` + `X-Filename` 头可实现零新依赖流式上传。
- **训练启动时自动强杀正在运行的 Playground**：看似省事但违反 R1（不得静默杀在跑任务），且可能打断另一标签页用户正在进行的对比测试；显式提示 + 一键确认停止更可控。

## 后果

- 零代码用户可在纯浏览器内完成「新建工程 → 拖入 CSV/JSONL 并映射列 → 一键推荐/建数/审计/训练 → 在线对比基座与微调问答」完整闭环。
- `serve/app.py.tpl` 改动会变更模板哈希，落地时须跑 `ftflow verify <name> --standalone` 确保 G1–G5 全绿，并遵循「不静默覆盖既有工程手改」的再生成契约。
- 新增 `agent/uploads/` 与 `playground` 路由后，需同步补充边界安全单测（路径穿越、413 超限、R2 阻断、R6 锁互斥、空闲退出）。

## 验收判据（GWT）

1. **REQ-UX-001（Web 创建与安全上传）**：Given 干净 workspace，When 依次调用 `POST /api/projects`、`POST /data/upload`（含中文 CSV）与 `POST /data/import`，Then 生成工程通过 `ftflow verify`、`datasets/source/raw.jsonl` 与 `sources.lock` 落盘；When 上传含 `../evil.jsonl` 或超 100 MiB 文件，Then 返回 400/413 且工程目录零污染。
2. **REQ-UX-002（Playground 对比与 R6 互斥）**：Given 训练完成含 `exp-001` adapter，When 启动 Playground 并调用 `/playground/compare`，Then 同屏返回基座（`use_adapter=false`）与微调（`use_adapter=true`）两条回答；When 训练 Job 在跑时调用 `/playground/start`，Then 返回 409（码 17），训练进程与 checkpoint 零受扰。
