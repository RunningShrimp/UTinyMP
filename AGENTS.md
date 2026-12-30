# AGENTS.md — model_train_framework

> 本仓库最高行为准则，面向人与 AI 助手；长文与领域资料放 `docs/`。
> 规则写成四元组：**当 X → 做 Y｜判据 Z｜检查 C**；删掉形容词仍要能判对错。

| 项 | 取值 |
| --- | --- |
| 负责人 | rs（单人 + AI 审查） |
| 基线日期 | 2026-12-29 |
| 适用范围 | 仓库全部代码、测试、文档、配置与 `templates/`；首期 Python 控制面 + CLI + web + SSH 远端 agent |
| 项目定位 | 双轮驱动：保留小白 Web 引导，主轴为外部 Coding Agent 安全执行内核（`SKILL.md` / 精简 `/mcp`）+ G1–G6 独立工程交付 + 自租云卡管家；Agent 规划诊断，Runtime 执行 |
| 本文件预算 | ≤400 行 / <32 KiB（目标 ≤360 行 / <30 KiB） |

## 0 怎么用与冲突裁决

### 0.1 优先级
**安全** > **可运行** > **在跑的训练/评测任务不受扰** > **用户当次指令** > **本文件** > **docs/ 与计划文档** > **个人风格**。上级覆盖下级时，在交付说明写明「覆盖哪条、为何」。

### 0.2 冲突裁决
| # | 当 | 做 | 判据 |
| --- | --- | --- | --- |
| 1 | 文档间规则冲突 | 按 0.1 裁决，两处同步或留一行指针 | 同一处读全，无两套口径 |
| 2 | 本文件与用户指令冲突 | 先执行指令并留痕，再问是否改本文件 | 确认后同提交更新 |
| 3 | 规则互斥或不可判定 | 标覆盖并删旧；不可判定者改四元组或删 | 关键词唯一命中；无形容词可判对错 |
| 4 | 本文件与实测冲突 | 以实测为准，改本文件并记基线日期 | 命令可复现表内输出 |

模糊词扫描（自查用，命中行必须改写）：

```bash
grep -nE '尽量|适当|合理|优雅|强大|完美|高质量|简洁|完善|丰富' AGENTS.md
```

上面这行本身会被自检脚本排除，别删。

### 0.3 事实分级与作废留痕
**实测 > 官方文档 > 推断**。可复现才算实测；文档标「官方文档」；推断只进 §1.3。作废事实写成 `~~旧值~~ → 新值（YYYY-MM-DD，原因）`；新增实测更新「基线日期」。

## 1 工程事实与门禁

### 1.1 事实表
| 项 | 取值 | 复核方式 |
| --- | --- | --- |
| 项目名 | model_train_framework（版本 0.1.0，未打 tag） | `uv run ftflow --version` |
| 技术栈 | Python 3.12（uv）· Pydantic v2 · PyYAML · FastAPI 0.162 + uvicorn 0.54 · React 19.3 + TS 5.9 + Vite 8.3（`web/`）· LLaMA-Factory 0.9.5（~~Unsloth 顺延 M8~~ → M5 `unsloth_trl` 与 Apple Silicon `mlx` 已离线落地（真机待验，见 §1.3），2026-12-29，LLaMA-Factory 无原生 GRPO/MLX/QAT）· Podman/Docker 双引擎（ADR-0033）· OpenSSH · SQLite（`state/jobs.db`/`chat.db` 已落地）；~~计划：MLflow file store~~ → 内置 `exp-NNN` 真源 + 配方可选透传 SwanLab/Trackio（2026-12-29，MLflow 3.x File Store 废弃且依赖 61 包） | `uv run python -V`、`node -v` |
| 语言 | Python（`src/ftflow/`）；TypeScript（`web/`） | `ls src/ftflow` |
| 构建与依赖 | `uv sync --frozen`、`uv lock --check`（35 包，退出码 0）；~~`uv build` 未验证~~ → CI 已验 wheel 与资源打包（2026-12-29，见 `.github/workflows/ci.yml`） | 重跑看退出码 |
| 测试 | 全量基线 `uv run pytest`：~~1301~~ → ~~1359 passed、2 failed（VM 基线）+ 1 时序抖动、1 skipped（2026-12-27）~~ → ~~2712 passed、0 failed、1 skipped（2026-12-29，131 文件）~~ → ~~2726 passed、0 failed、1 skipped（2026-12-29，133 文件）~~ → ~~2766 passed、0 failed、1 skipped（2026-12-29，133 文件）~~ → ~~2769 passed、0 failed、1 skipped~~ → 2772 passed、0 failed、1 skipped（2026-12-29，133 文件三片全量基线；容器测试 `tests/test_container.py:91` 需 `FTFLOW_CONTAINER=1`）；前端 Vitest 23 文件 170 passed（主包 `React.lazy` 845.50 kB，10 懒分包；`tsconfig.test.json` 严格类型门禁 0 error）；Rust `ftflow-desktop-core` `cargo test --locked` 18 passed、0 警告；本地隔离服务 `/api` 与 `/mcp` 冒烟实测 200/201/403 全绿 | 重跑看 passed/failed/skipped |
| 静态检查与 CI | `uv run ruff check .`、`uv run mypy`、`pnpm -C web build`（含 `tsc --noEmit`）、`scripts/fitness_check.sh`（零棘轮：禁 `core→api/supervisor/runtime/agent/deploy/cli/adapters`、禁 `deploy→supervisor/agent`、禁 `core/` 非 `spec.py` 引擎字面量；远端 agent 已迁至 `deploy/remote_agent.py`）；CI 见 `.github/workflows/ci.yml` | 重跑看退出码 0 |
| 运行与退出码 | `uv run ftflow <子命令>`（见 `README.md`、`--help`）；21 退出码（唯一真源 `core/errors.py`）：0 OK / 2 CONFIG / 3 PARSE / 4 SOURCE / 5 QUALITY_GATE / 6 APPROVAL / 7 RECOVERY / 8 EXPORT / 9 RUNTIME / 10 PREFLIGHT / 11 LEAK / 12 VERIFY / 13 REMOTE_UNREACHABLE / 14 BUDGET / 15 TEACHER / 16 CONTAINER / 17 CONCURRENT / 18 FINGERPRINT / 30 CONVERSATION_NOT_FOUND / 31 INVALID_STATE / 32 APPROVAL_DECIDED | 对照 `ALL_EXIT_CODES` |
| 本机环境 | 开发基线 macOS arm64 / M4 / 24 GB（python 3.15.1 / node 26.12.0 / uv 0.13.1）；CI Linux Node 22 / Python 3.12 | `python3 --version`、`node -v` |
| 运行镜像 | `ftflow-runtime:0.1`（`pyyaml==6.0.3`）；`ftflow-train:0.1`（torch 2.15.0 CPU + LLaMA-Factory 0.9.5）；`ftflow-train-gpu:0.1`（CUDA 13 默认，build-arg 可切 cu118/121/124/130，ADR-0033）；非 root 运行（`--userns=keep-id` / `--user uid:gid`）；digest 钉进 `runtime.image_digest` | `ftflow image build [name]` |
| 训练环境 | 正式训练 Linux + NVIDIA 单机；macOS 现状 MPS ~~≤1B LoRA~~ → 宿主 LoRA（按统一内存预算估算，禁 QLoRA，`.cache/modelscope` 存 Qwen2.5-0.5B；2026-12-29，对齐 PRD §8.3 #8）；M5 原生 MLX Adapter 已离线落地（真机待验，见 §1.3）（解锁统一内存 QLoRA/VLM，2026-12-29） | `docs/guide/local-training-smoke.md` |
| uv 缓存 | 沙箱需设 `UV_CACHE_DIR=<repo>/.cache/uv`、`UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` | `uv python list` |
| 远端派发 | agent 绑 127.0.0.1 经 ssh urllib 调；失联 60s 标 `lost`、重连补收；指纹钉 `~/.ftflow/known_hosts`（变退 18）；代码指纹与原子升级回滚（ADR-0010/0032）；无嵌套容器云卡走 `managed_venv`（ADR-0033）；detached 字节/行边界增量遥测 `/jobs/{id}/telemetry` 已落地（ADR-0032） | ssh 跑 `ftflow train --target` |
| 对话闭环 | chat 全回合链真机已通（2026-11-17）；send 做终态对账；REPL `/approve` 批准，部署 L3 不代批 | `docs/guide/chat-e2e.md` |
| 里程碑底座 | 体检/5步（ADR-0025）；数据台（ADR-0026）；监控自愈（ADR-0027）；评测/导出（ADR-0028）；两阶段合成/多币种（ADR-0029）；双源拉取/数据集（ADR-0030）；对话助手/卡片深链（ADR-0031）；云卡向导/原子升级/detached 遥测（ADR-0032）；Podman/Docker 双引擎/动态 CUDA/`managed_venv`（ADR-0033）；M3-C（`REQ-CLOUD-004`/`REQ-EVAL-103`）与 Playground 回流飞轮已落地；M4-A 跨平台/FinOps/文档造数（ADR-0034）；M5 多引擎/RFT/Tool-Calling/VLM（ADR-0035）已离线落地；v2.0 Safe-AutoResearch/精简 `/mcp`/Trace 导入/换底座回归/Distill 2.0（ADR-0036）已离线落地；Wave 6 加固/AdvancedLabsPanel/OpenAPI 契约同步已离线落地；Wave 7 代码拆分/跨模态 OOM 自愈修复/全量测试基线清零与实时 `/api`+`/mcp` 冒烟已离线落地；Wave 8 `--compact` CLI 对等/多引擎 G1–G6 独立工程/P0 数据守卫/Web ROI 与错误边界已离线落地；M4-B Tauri 2 桌面端底座（ADR-0037，core 实测待 3 端 CI）；Wave 9 移植加固 PR #3 RTX 3080 Ti 云卡修复（只读脚本重定位/`PROBE_SCRIPT` Conda/`_runtime.py` 同步/非容器 env）、`llama.cpp` `b13801` 四平台核验 SHA-256 与安全下载器、M4-B R1 交互式安全退出确认弹窗与 `local_ci.sh` `act` 门禁（2026-12-29）；Wave 10 收口 Reviewer Minor 加固、拆分 `routes_data.py`→`_routes_data_ingest.py` 与 `DataLabPanel.tsx`→`dataLabHelpers.ts`、补齐 `LlamaCppConfirmModal`/`dataLabHelpers` 单测并同步 `README.md`/`gates.md`（2026-12-29）；Wave 11 收口 ingest Minor、拆分 `dataset_hub`/`model_export`/`TargetsPanel` 并新增 `web/tsconfig.test.json` 测试类型门禁（2026-12-29）；Wave 12 拆分 `routes_projects`/`importer`/`ChatView`/`TargetsPanel`/`PlaygroundPanel` 并收口 Wave 11 Minor；Wave 13 拆分 `generator`/`_cmd_project`/`PublicDataset`/`DataLab`/`NewProject` 并收口 Wave 12 Minor；Wave 14 拆分 `recovery`/`upgrade_regression`/`ProjectManage`/`NewProject`/`Playground`（`components` 零 >1000 行）并收口 Wave 13 Minor；Wave 15 拆分 `routes_data`/`routes_mcp`/`_cmd_ops`/`App`/`lib/api`（手写 `web/src` 零 >1000 行）并收口 Wave 14 Minor；Wave 16 拆分 `dataset_hub`/`model_export`/`routes_projects`/`_chat_store`/`remote` 并收口 Wave 15 Minor；Wave 17 拆分 `routes_data`/`selector`/`data_workbench`/`dispatch`/`_planner_actions`（除 `remote_agent` 外零 >=1100 行）并收口 Wave 16 Minor | 单测、Vitest 与 `node web/scripts/check_hygiene.mjs` |

### 1.2 门禁四档
完整命令见 `docs/guide/gates.md`。提交前必过：构建+静态检查、测试（退出码 0）、`scripts/fitness_check.sh`（退出码 0）；改 `web/` 加前端构建与 `node web/scripts/check_hygiene.mjs`。按改动加跑：CLI/Spec/生成器→运行冒烟；容器→容器；adapter/配方→训练；评测审计→评测；蒸馏→蒸馏·离线；画像/提案/收集→数据 Agent；API/前端/SSE→Web 写操作；supervisor/daemon→daemon。未跑档写「未验证」并进 §1.3。

### 1.3 待验证区
格式：`项 — 现状 — 复核方式 — 期限`。验证完搬入 §1.1/§1.2 并删除。

| 项 | 现状 | 复核方式 | 期限 |
| --- | --- | --- | --- |
| M3-A/B/C 真实云卡 GPU 端到端闭环 | RTX 3080 Ti `managed_venv` 重定位、探测与 `_runtime.py` 同步修复已移植合入（Wave 9 / PR #3）；AutoDL 与 Runpod 完整端到端闭环（含 `cu118/121/124`、Docker `--gpus`、遥测与远端导出/试聊）仍待真机实测 | 在 AutoDL 与 Runpod 实测 `ftflow train --target`、远端导出与试聊并附日志 | 阶段 0 验收前 |
| M4-A 跨平台与外部集成真机核验 | 仅 Linux VM 离线验证，Windows `LockFileEx`/`icacls`/`SSH_ASKPASS`、macOS/Windows CI、Runpod/AutoDL/Vast.ai 实盘 API 与 `docling`/`mineru` 二进制未实测 | 推送三端 CI 与真实环境冒烟并附日志 | M4-A 正式发布前 |
| M5 多引擎与 VLM 真机核验 | 仅无 GPU Linux VM 离线验证，CUDA `unsloth_trl` DAPO/FP8/NVFP4/QAT、Apple Silicon `mlx-lm`/`mlx-vlm` `--dequantize` fuse、`llama-imatrix` 与 `mmproj` 双文件 GGUF 未实测 | 在 CUDA 与 Apple Silicon 目标机实测并附日志 | M5 正式发布前 |
| v2.0 实盘与外部客户端核验 | 仅无 GPU Linux VM 离线验证，真实 Claude Code/Cursor 客户端接入精简 `/mcp`、vLLM OPD 前缀 logprobs 与过夜 Safe-AutoResearch GPU 闭环未实测 | 联调真实 MCP 客户端并在 GPU 目标机跑通 OPD/AutoResearch 并附日志 | v2.0 正式发布前 |
| M4-B 桌面壳三端打包与签名 | 离线 Linux VM 无 `crates.io` 与 WebKitGTK，仅完成 `ftflow-desktop-core` 实测与打包脚本/配置校验 | 跑三端 CI（`desktop-core`/`desktop-release.yml`）与 SignPath 签名烟雾并附日志 | M4-B 正式发布前 |

## 2 不可妥协底线

### 2.1 安全
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 提交密钥/token/SSH 密码 | 放 `.env` 或系统 keyring，`.env` 入 `.gitignore` | 仓与日志无真实凭据 | `git grep` 只命中占位 |
| 2 | 删文件/目录/数据 | 先确认绝对路径与备份再删 | 有备份或可重建命令 | 删除前打印绝对路径 |
| 3 | 跑改环境脚本 | 先 dry-run 或只读检查 | dry-run 输出符合预期 | `--dry-run` 或先 `ls` |
| 4 | 引入新依赖 | 固定版本并写进依赖清单 | lock 文件含该版本 | `git diff` 见 lock 变化 |

### 2.2 可运行
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 合并代码 | 跑 §1.2 已转真门禁 | 退出码 0 | 交付说明附输出摘要 |
| 2 | 本地起服务 | 固定端口与启动命令 | 探活返回 200/预期 JSON | `curl -fsS` |
| 3 | 常驻进程 | 进程管理器或后台托管 | 有 PID 与日志路径 | 交付说明写启停命令 |
| 4 | 改启动/构建配置 | 同提交更新 §1.1/§1.2 | 文档与实测一致 | 按复核方式重跑 |
| 5 | 开新任务 | 一任务一分支一 worktree | 分支名含任务号 | `git branch --show-current` |

### 2.3 数据不丢
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 覆盖数据集/配置/记录 | 先快照或写新版本，不原地覆盖 | 旧版仍可读 | 版本号/快照路径 |
| 2 | 批量改数据 | 先 dry-run 出 diff 与计数 | 计数与预期一致 | diff 抽样 |
| 3 | 删除数据/产物 | 走审批门记录理由与范围 | 审批记录落盘 | §2.6 R4 |
| 4 | 写训练产物 | 落 `artifacts/`，文件名带版本 | 可追溯实验 ID | 前缀含 `exp-<NNN>` |

### 2.4 信任边界校验
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 收外部输入（API/文件/CLI/Agent） | 边界校验类型、范围、大小 | 非法输入返 4xx 非 500 | 边界测试 |
| 2 | 跨服务/进程调用 | 校验状态与载荷结构 | 失败带明确错误码 | 契约测试 |
| 3 | 渲染用户/数据内容 | 转义或结构化渲染 | 无注入路径 | 组件测试 |
| 4 | 读外部文件/URL | 限大小与协议，拒路径穿越 | 白名单外失败 | 单测 |
| 5 | 连远端主机 | 首次展示指纹由人确认，此后只认已钉指纹 | 指纹变退 18 | `target test --accept-new-host-key` |

### 2.5 可观测
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 新增长任务/Job | 写结构化状态与阶段事件 | 状态可从库还原 | §3.4 状态机 |
| 2 | 新增外部调用 | 日志含 correlation id 与耗时 | 一次请求可串起 | 日志可 grep |
| 3 | 训练/评测启动 | 落 `cmd.json`（完整命令+版本+git hash） | 可逐字复现 | §6.7 |
| 4 | 失败 | 记错误码、输入摘要、堆栈（`error.json`） | 不看现场能定位 | 交付说明 |

### 2.6 训练工程红线
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| R1 | 想杀/重启在跑任务或容器 | 不杀；走 Job 状态机与 §3.4 重试 | 进程与 ckpt 保持 | 先看状态与日志 |
| R2 | 想改评测集或混入训练 | 评测集只读隔离；发布前审计 | 0 条逐字重叠 | `ftflow audit` 退 0；缺分片退 11 |
| R3 | Agent 想拼 shell/直起训练 | 只调结构化工具，经 Runtime/Worker | 单一执行路径 | `grep -rn "shell=True"` 只命中 runtime |
| R4 | 破坏性/高成本动作 | 删数据/付费批量/高成本 GPU/发布模型/破契约/新依赖/改环境均须审批 | 有 approval 记录 | §7.3 |
| R5 | 想 `git add -A` 或提权重/数据 | 只 add 显式文本；大文件入 `.gitignore` 与 pre-commit | diff 无大文件 | `git diff --stat` |
| R6 | GPU 任务并发 | 同 GPU 训练独占串行；本机 MPS 不占远端锁 | 无并发 GPU 任务 | `core/locks.py` flock/LockFileEx；冲突退 17 |
| R7 | 改在跑进程脚本/配置 | 只对下次启动生效并注明 | 当轮参数不变 | `cmd.json` 对比 |
| R8 | 续训 | 不改超参、不手载权重；从最新可恢复 ckpt 起 | 凭证可比对 | 交付附凭证 |
| R9 | 改 LoRA rank | 先 merge 旧 adapter 再新训 | 不覆盖旧权重 | 产物目录 |
| R10 | 评测 | 走服务化 API，不解析 CLI stdout | 结果结构化落盘 | 评测报告路径 |
| R11 | 起正式训练 | 经 supervisor/远端 agent；容器优先，无容器云卡/本机用托管隔离 venv | 无绕过直跑 | `ps` + 模式/digest |
| R12 | 生成工程入库 | 生成即 `git init`；权重/数据/ckpt 不入库 | 仓无大文件 | `git status` + 体积检查 |

## 3 架构契约

### 3.1 分层与依赖方向
控制面 `web/` + `src/ftflow/{api,core,supervisor}`，执行面 `src/ftflow/{runtime,adapters}`，支撑层 `src/ftflow/deploy`；`templates/` 与 `skills/` 属平台本体，`projects/` 为生成物。**规划中（未落地）**：`src/ftflow/infra/`（PG；~~MLflow~~ 已改为内置 `exp-NNN` 真源 + 配方可选透传 SwanLab/Trackio，2026-12-29）。

```text
web/                    React GUI（TS）：只经 HTTP API 调控制面
desktop/                M4-B 桌面壳（Rust/Tauri 2 + python-build-standalone + uv；仅托管 Web 控制面，守 R1 不杀训练任务）
src/ftflow/cli/         命令行入口：参数解析与调用
src/ftflow/api/         控制面入口：FastAPI 路由、鉴权、组合根装配
src/ftflow/core/        领域核心：Spec、DSL 校验、Compiler、Job 状态机、生成器、导出、画像
src/ftflow/agent/       数据 Agent：画像、提案（proposals.py）、收集（collect.py）、执行（apply.py）
src/ftflow/supervisor/  守护进程：daemon、容器启停、心跳、重启与回收（状态写 state/）
src/ftflow/runtime/     执行面：蒸馏 Worker（distill.py）；只消费 Spec 与事件
src/ftflow/adapters/    适配器：llamafactory、unsloth_trl、mlx、container（Podman/Docker）；固定 CLI/独立进程
src/ftflow/deploy/      远程部署：SSH、目标登记、agent 安装与派发；不持训练进程
skills/                 外部 Coding Agent 技能文档（agentskills.io SKILL.md）
templates/              生成器模板：工程骨架、脚本、recipe、蒸馏配置
projects/               生成物（不入库，独立 git 仓库）
```

| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 写 import | 依赖朝内：web→api→core；agent/supervisor→core；adapters/runtime 实现 core 接口；api 组合根装配 | 无反向依赖（零棘轮，规则见 `scripts/fitness_check.sh`） | `bash scripts/fitness_check.sh` |
| 2 | core 需外部能力 | core 定义 Protocol，外层实现 | core 无框架 import | `grep -rn "fastapi\|sqlalchemy" src/ftflow/core/` 为空 |
| 3 | runtime 读项目数据 | 读 Spec 或事件载荷，不读 API DB 表 | 无跨平面直连 | code review |
| 4 | 新建目录/层 | 先改 §3.1 再建目录 | 树与仓一致 | `find . -maxdepth 2 -type d` |

公共契约（Spec schema、事件名、API 路由）单点定义；落地相对引用须校验存在。

### 3.2 统一 DSL 与三入口
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 加配置字段 | 先改 Canonical Spec 再出 JSON Schema | 三入口同字段 | schema 快照测试 |
| 2 | GUI/YAML/SDK 同能力 | 编译到同一 Spec，单一执行逻辑 | 仅 compiler/runtime 各一处 | code review |
| 3 | 引擎独有参数 | 放 `backend_options` | 统一字段稳定 | Spec diff |
| 4 | 破坏性 schema 变更 | ADR + 升版本 + 迁移函数 | 旧 YAML 可迁或明错 | 迁移测试 |
| 5 | Spec 校验失败 | 返 JSON Pointer + 原因 | 可定位字段 | 单测 |

### 3.3 插件与后端适配
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 接新引擎 | 加 adapter + 能力声明 + 契约测试，不改 core | core 无引擎字面量分支 | `scripts/fitness_check.sh` |
| 2 | 选后端 | 按能力声明（task/method/精度/多卡/量化）与版本 | 不匹配给候选与原因 | 选择器单测 |
| 3 | 调引擎 | 固定版本 CLI/独立进程，不 import 内部 | lock/镜像钉死 | `cmd.json` |
| 4 | 升引擎 | 先契约测试与冒烟再改版本 | 契约全绿 | 变更记录 |

### 3.4 接口与事件
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 命名接口/事件 | `资源.动作` 或 `<domain>.<subject>.<action>` | 命名一致 | 路由清单 |
| 2 | Job 状态迁移 | 仅经 Job Manager：`queued → running → succeeded/failed/cancelled/lost`；`failed` 仅人工 retry 回 `queued`；`lost` 仍算在跑，重连可落终态 | 无绕过写状态 | 状态迁移单测 |
| 3 | 事件载荷 | 只放值类型与 ID | 可序列化 | 类型检查 |
| 4 | 写接口与列表 | 支持 `Idempotency-Key`、RFC 9457 Problem Details；列表 cursor 分页+白名单过滤排序 | 重试幂等、响应有上限 | 接口测试 |

### 3.5 Agent 边界
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 设计 Agent | 仅理解、规划、生成 Spec、分析、诊断；不直接执行 | 不持训练进程 | 进程树 |
| 2 | 调工具 | 走结构化工具/MCP，参数 schema 校验 | 无自由 shell | 工具清单 |
| 3 | Agent 写操作 | 只读自动；可逆写自动+审计；高危/高成本按 R4 审批 | 每次写有审计 | 审批表 |
| 4 | 改配置/数据 | 出 diff、可回滚、无隐藏状态 | diff 可贴交付说明 | `git diff` |
| 5 | 诊断失败 | 自动重试 ≤2 次（30s/120s）；自愈白名单仅 `batch_size`/`grad_accum`/`cutoff_len`；结论引用日志/指标/状态路径 | 白名单外无改动 | findings 格式 §6.6 |

### 3.6 生成物契约（G1–G6）
生成工程（`projects/<name>/`）独立于平台，验收 `ftflow verify <name> --standalone` 退出码 0（真源 `core/verify.py`）：
- **G1** 不 `import ftflow`
- **G2** `README` 三条命令在干净 venv 可跑通
- **G3** 路径全相对工程根
- **G4** 引擎与依赖版本钉死（含 PEP 508 平台条件标记）
- **G5** 移走平台目录后仍能跑
- **G6** 生成物不含 `agent`（`project.yaml` 无 `agent` 段，无 `proposals/`、`experiments/agent/`）

违反任一不得导出；重生成时出 diff 不静默覆盖手改。

## 4 代码规则
| # | 当 | 做 | 判据 |
| --- | --- | --- | --- |
| 1 | 命名 | 模块 `snake_case`；类 `PascalCase`；常量 `CONSTANT_CASE` | 同类一致 |
| 2 | 函数 | 单一职责；参数 ≤5（超出用请求对象）；≤50 行 | 一眼读完 |
| 3 | Python 类型 | 公开函数全注解；边界用 Pydantic | `mypy` 0 error |
| 4 | TS 类型 | `strict: true`；禁 `any`，未知用 `unknown` 收窄 | `tsc --noEmit` 0 error |
| 5 | 注释/常量 | 注释只写「为何」与坑；魔法数提具名常量 | 无裸数字 |
| 6 | TODO | `TODO(shortcut): 原因 + 触发条件` | 可 grep |
| 7 | 收尾 | 删死代码、旧注释、未用 import | diff 干净 |
| 8 | 重复 | 第二次出现抽公共函数 | 无重复块 |
| 9 | 提交 | 一提交一事，message 写「为何」 | `git log --oneline` |
| 10 | 契约变更 | 生成 OpenAPI/JSON Schema；破契约升主版本 | 契约入库 |
| 11 | 前端组件 | 只做展示与交互，业务判定在 core/api | 无业务规则 |

## 5 设计判据

### 5.1 极简阶梯
1. 不写 → 2. 配置 → 3. 单函数 → 4. 单模块 → 5. 复用依赖 → 6. 新抽象（交付说明须写前五步为何不够）。

### 5.2 SOLID 与模块判据
每模块单一公共 API；包入口只导出与装配；循环依赖拆接口不用延迟 import（详见 `docs/guide/solid.md`）。

### 5.3 MVP 边界与扩展点
自研五件：工程生成器、统一 DSL/SDK、Pipeline Runtime、Agent Orchestration、Lineage；其余复用开源。

| # | 当 | 做 | 判据 |
| --- | --- | --- | --- |
| 1 | 加方法/引擎 | ~~首版 SFT/LoRA/QLoRA + 单机；GRPO/DPO/多节点另立 ADR~~ → DPO/GRPO 与多引擎（`llamafactory`/`unsloth_trl`/`mlx`）已按 ADR-0035 接入；多节点仍须另立 ADR（2026-12-29） | 引擎名仅进 `core/spec.py`，`fitness_check.sh` 退 0 |
| 2 | 抽插件抽象 | 第二个 adapter 前不抽 SPI，第三个再抽 | 无空转抽象 |
| 3 | 实验追踪 | ~~复用 MLflow（规划中）~~ → 内置 `exp-NNN` 真源 + 配方可选透传 SwanLab/Trackio（2026-12-29），不自研 tracking 表 | 无自研 tracking 表 |
| 4 | 重型编排 | 先轻量 DAG Runner；Dagster 需数据资产证据 | 有理由 |
| 5 | 拆服务/K8s | 先模块化单体；拆分须规模/隔离证据 | 有数据支撑 |
| 6 | macOS 本机 | 单测/API/GUI/CLI + ~~≤1B LoRA~~ → 宿主 LoRA（现行 MPS 按统一内存估算禁 QLoRA；M5 切 MLX 解锁 QLoRA，2026-12-29）；NVIDIA 显存结论仅 Linux 训练机 | 日志标明硬件 |

## 6 过程与产物

### 6.0 四学科一条链
跨模块走五段：澄清（spec + REQ-ID/GWT）→ 设计（ADR `REQ:` + 图）→ 计划（task→REQ-ID）→ 实现（代码+测试+门禁绿）→ 验收（四列：REQ/判据/结果/证据）。五视角过出口（需求/设计/实现/安全/成本）。

### 6.1 三档流程
- 小改（单文件无契约变化）：读 → 改 → 门禁 → 交付。
- 单功能（单模块有测试）：澄清 → 简版 spec → 实现+测试 → 门禁 → 验收。
- 跨模块（改契约/数据/分层）：完整 §6.0 + ADR + 变更清单。

### 6.2 需求与验收句式
- EARS：`当 <触发>，系统应 <行为>，以便 <价值>`。
- GWT：`Given <前置> When <动作> Then <可观察结果>`。
- ID：`REQ-<域>-<序号>`，贯穿 spec/plan/测试名/验收；判据须带阈值、输出或命令。

### 6.3 图种与触发条件
跨模块调用/事件→时序/流程图；改分层/目录→组件图+§3.1 树；改数据流/管道→数据流图；改状态机→状态图。标题带 REQ/ADR。

### 6.4 spec / plan / 验收
spec 13 节（背景/目标/非目标/角色/场景/功能/非功能/契约/异常/依赖/参考/验收/开放问题）；冻结要求 ID 全、验收可执行、非目标明、开放问题有 owner/期限、变更走 §6.5。模块 spec 在 `docs/spec/modules/`；plan 含「参考」行；验收四列：REQ-ID / 判据 / 结果 / 证据。

### 6.5 变更留痕
改需求/契约/数据/目录/依赖同提交更新 spec/ADR/图/plan/测试；commit 写「为何、影响、回滚」。

### 6.6 多智能体协作
| # | 当 | 做 | 判据 |
| --- | --- | --- | --- |
| 1 | 拆并行任务 | 按写作用域互不重叠切分 | 无双写同文件 |
| 2 | 需评审 | 起只读评审 agent，给 checklist 与 diff 不给结论 | 产出 PASS/FAIL + 证据 |
| 3 | 报问题 | findings：`位置 + 问题 + 证据 + 建议`；两轮未闭环停下问人 | 不空转 |
| 4 | 长任务 | 一任务一分支一 worktree，合前过门禁 | 分支可回滚 |
| 5 | 合并前 | Lead 看完整 diff 与测试输出 | 不只看自述 |

### 6.7 生成物目录契约
生成工程目录（`projects/<name>/` 或 `ftflow export`）：

```text
<project>/
  project.yaml ftflow.lock .git/ .gitignore
  README.md requirements.txt launch.sh launch.py build_data.py eval.py
  train/{train.py,recipe.yaml}  serve/app.py
  datasets/{source,processed,validated}/   # processed/vNNN 不可变 + dataset.yaml
  pipelines/data_pipeline.yaml  recipes/llamafactory_sft.yaml
  distill/{teacher.yaml,prompts,tasks,cache,traces,reports}/
  experiments/exp-<NNN>/                   # cmd.json / summary.json / status.json / vram.json / error.json
  artifacts/{checkpoints,adapters,exports}/
  reports/{data_quality,evaluation,leakage,distill,profile}.json generation.md
```

Agent 属控制面，提案/审计/快照写 workspace `agent/{proposals,audit,snapshots}/<name>/`（ADR-0004、G6）；工作区级云卡 FinOps 审计写 `agent/audit/_cloud/events.jsonl`。

| # | 当 | 做 | 判据 |
| --- | --- | --- | --- |
| 1 | 生成文件 | 仅写上述路径 | 无顶层平行目录 |
| 2 | 数据版本 | 快照不可变，新处理出新版记哈希 | 旧版可读 |
| 3 | 训练产物 | 落 `artifacts/` 带 `exp-<NNN>` | 可追溯实验 |
| 4 | 长任务 | 独立 Worker 启动 | Agent 不持进程 |
| 5 | 每轮完成 | 落权重、ckpt、日志/指标、summary.json、cmd.json | 缺一不算完成 |
| 6 | 证据目录 | 只增不删 | 历史可回溯 |
| 7 | 数据 Agent 提案 | 只写 workspace `agent/proposals/<name>/` | 不碰 `datasets/` 与生成工程 |
| 8 | 执行已批准提案 | 先确认/`--yes`，改前快照，事后审计 | 审计含 id/时间/命令/哈希 |

## 7 交付清单

### 7.1 提交前逐条勾
- [ ] §1.2 必过档退出码 0；未验证档写明。
- [ ] 只改作用域内文件；`git diff` 无意外。
- [ ] 契约变动同步更新 schema/文档/测试。
- [ ] 无未登记 TODO(shortcut)、死代码、调试输出；权重/数据未入 git。
- [ ] 交付说明按 §7.2 写全。

### 7.2 交付说明五行
1. 改了什么；2. 证据（命令/退出码/输出/测试数）；3. 砍了什么；4. 假设与风险；5. 回滚方法。

### 7.3 先问再做
唯一审批清单见 §2.6 R4；命中即先问并留 approval 记录。

### 7.4 禁止
- 编造命令、输出、测试结果；`git add -A` / `push --force` / 改历史。
- 密钥/token/真实用户数据入代码/日志/文档。
- Agent 拼 shell 或持训练进程；在跑训练时杀进程、改环境、起第二 GPU 任务。
- 用「没报错」代替类型检查与测试；跨模块 import 内部实现或跨平面直连 DB。

### 7.5 检索与沉淀
开工前搜 `docs/`、`AGENTS.md`、spec/ADR，未命中记「已查，无」。收工后：设计→`docs/design/`；决策→`docs/adr/`；方法→`docs/guide/`；坑→§1.3；操作→`README.md`；可复用流程→skill。

## 模块 B 动态类型
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| B1 | 公开函数/方法 | 参数与返回全注解；边界用 Pydantic/dataclass | 注解齐全 | `mypy` |
| B2 | 收外部数据 | 边界运行时校验 | 非法明确失败 | 边界测试 |
| B3 | 权限/持久化/危险操作 | 显式失败分支，不吞异常 | 失败路径有测试 | 分支覆盖 |
| B4 | 判类型正确 | 靠注解+校验+测试 | 静态检查 0 error | CI 门禁 |

## 模块 D 单人团队
- 流程不含需第二人的步骤；评审换上下文 agent 自查出 PASS/FAIL（§6.6）。
- 文档分 `docs/{spec,design,adr,guide}/`（模块 spec 在 `docs/spec/modules/`）；门禁靠脚本与 CI（§1.2）。
