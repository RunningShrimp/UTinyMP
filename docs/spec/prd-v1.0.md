# PRD v1.0 · ftflow 面向小白用户的一站式微调训练平台

> 本文档定义 `ftflow` 从「面向算法工程师的工程化 CLI/控制台（v0.1）」演进为「**面向小白用户的个人本地 + 自租云卡一站式微调训练平台（v1.0）**」的完整产品需求、分期路线图（M1~M5）与验收判据。
> 本版保留 `v0.1` 的确定性核心、安全红线（R1–R12）与独立工程导出契约（G1–G6）；既有 `v0.2.3` 文档（`docs/spec/prd-v0.2.md`）与模块化规格（`docs/spec/modules/`）继续作为工程底座基线。

| 项 | 取值 |
| --- | --- |
| 版本 | v1.0 |
| 日期 | 2026-12-26（`2026-12-29 战略修订`） |
| 负责人 | rs |
| 评审状态 | 已定稿（2026-12-26 批准；2026-12-29 战略修订已同步 `AGENTS.md`，依据 `docs/guide/strategy-and-painpoints-research-2026.md`） |
| 上游文档 | `AGENTS.md`、`docs/spec/prd-v0.2.md`、`docs/adr/0021-unified-error-codes-and-exec-events.md`、`docs/adr/0022-web-novice-onboarding-and-playground.md`、`docs/adr/0023-model-weight-export-and-env-doctor.md`、`docs/design/agent-workflow/06-product.md`、`docs/guide/strategy-and-painpoints-research-2026.md` |
| 选定演进方案 | 方案 A（`2026-12-29 战略修订`细化为 **A1 → A2**）：M1~M3 Web+API 高速迭代 → **M4-A** 跨平台内核 + Python 托盘/浏览器 `--app` + WinGet/`uvx` + WSL2 优先 → **M4-B（按需后置）** Tauri 2 + `python-build-standalone` + `uv` + SignPath 免费签名 |
| 里程碑范围 | M1~M3-A/B（已落地，待真机 GPU 验收）→ **阶段 0 / M3-C** → **M4-A** → **M5** → **v2.0（按需 M4-B）**（`2026-12-29 战略修订`） |
| 适用范围 | 控制面 `src/ftflow/{api,core,supervisor,agent}`、执行面 `src/ftflow/{runtime,adapters}`、支撑层 `src/ftflow/deploy`、Web 前端 `web/`、工程模板 `templates/project/`、容器镜像 `docker/`、外部 Agent 技能 `skills/ftflow/SKILL.md`（阶段 0）、未来桌面壳（M4-B 另立 ADR 确认目录） |

---

## 1 背景与动机（Intent & Why）

### 1.1 现有底座（v0.1 实测盘点）

基于 2026-12-26 对全仓库代码与文档的梳理，`ftflow v0.1` 已经具备一套扎实的工程底座，绝非从零原型：

- **统一 Spec 与可独立导出工程**：`src/ftflow/core/spec.py` 定义 Pydantic v2 Canonical Spec，`src/ftflow/core/verify.py` 强制校验 G1–G6 独立契约（零 `import ftflow`、三条命令可跑、路径相对、版本钉死、移走平台可跑、Agent 留平台侧）。
- **单机与远端调度安全护栏**：`src/ftflow/supervisor/service.py`、`src/ftflow/supervisor/recovery.py` 与 `src/ftflow/core/locks.py` 已实现 detached 后台托管、GPU 独占锁（R6）、OOM 白名单自愈与指标规则监控；`src/ftflow/core/audit.py` 已实现 R2 训练/评测泄漏 fail-closed 审计（退出码 11）。
- **远端 GPU 派发与离线蒸馏**：`src/ftflow/deploy/remote.py`、`src/ftflow/deploy/dispatch.py` 已实现 SSH 主机指纹钉死（退出码 18）、Loopback 远端 Agent、Podman GPU 容器训练与显存采样回传；`src/ftflow/runtime/distill.py` 已实现 OpenAI 兼容与 Anthropic Messages 教师蒸馏。
- **初版新手能力（ADR-0022 / ADR-0023）**：Web 默认简洁模式 4 步向导（`web/src/App.tsx`）、3 步新建 + 拖拽流式上传与列映射（`web/src/components/NewProjectModal.tsx`）、单进程 `disable_adapter()` 基座 vs 微调在线试聊（`web/src/components/PlaygroundPanel.tsx`），以及 CLI 端 `ftflow up`、`ftflow doctor`、`ftflow model export`。

### 1.2 为什么小白用户今天仍会卡死（7 大真实断点）

尽管工程底座完善，`v0.1` 仍是从「算法工程师工具」长出来的，小白走一遍「打开平台 → 拿到可用模型」全链路会在以下 7 处断头：

1. **Day-0 门槛高、环境与设置割裂**：控制面与训练 venv 分离；仅支持 POSIX（无 Windows）；容器锁死 Podman 不支持主流云卡预装的 Docker；`docker/ftflow-train-gpu.Dockerfile` 要求 CUDA 13 且缺 `bitsandbytes`/`flash-attn`/`liger-kernel`（推荐器却会推荐）；Web 无设置中心，LLM/蒸馏 API Key 全靠命令行环境变量，顶栏 `token（可选）` 明文框极易误导小白。
2. **「没数据」走不通，「有数据」缺工作台**：Web 与对话均无内置示例一键体验，也不支持 `.xlsx`；`src/ftflow/api/routes_data.py` 已有的搜索/采集/切分接口与蒸馏造数据未接入小白主流程；导入后不渲染 `reports/profile.json` 画像、无法在线预览/修正坏行或处理泄漏重叠；`src/ftflow/core/profile.py` 用 `chars/4` 低估中文 token 2–4 倍。
3. **选型与调参仍绑死 YAML 与术语**：新建弹窗强制英文正则项目名、手输模型 ID、默认硬编码 `qlora`（导致 Mac/CPU 踩坑）；推荐卡片（`web/src/components/RecommendCard.tsx`）裸露 `rank16/alpha32`/`liger`/`fa2`/`bs×ga` 术语且只能盲接唯一推荐；Web 中无法切换模型或改训练超参，只能手动改 `project.yaml`；模型下载仅支持 ModelScope 且无进度条。
4. **编排易断、监控难懂、容器与自愈有真 Bug**：步骤 1（选型）反置在步骤 2（上传数据）之前；一键串联仅存在于浏览器内存（刷新/切页即断）；监控状态全英文、缺进度条与曲线自动刷新；远端 detached 任务训练期无实时日志与曲线；容器训练缺 `--name ftflow-<job_id>` 可能导致停止后容器残留；OOM 自愈仅扫描日志尾 8 行且白名单耗尽时审批为空操作；前端未接入 `POST /api/projects/{name}/jobs/{job_id}/heal/decision`。
5. **评测与在线试聊在真实模型上易炸且仅限本机**：`templates/project/eval.py.tpl` 与 `templates/project/serve/app.py.tpl` 默认 fp32 加载基座（QLoRA 训完 7B 后直接 OOM），且模型缓存查找路径与 `src/ftflow/core/models.py` 不一致会触发重新联网下载卡死；评测只生成 48 token 且无白话解读与 LLM Judge；Playground 仅限本机 `127.0.0.1` 单轮非流式，无卡笔记本无法试聊云端训完的大模型。
6. **Web 端模型导出与项目生命周期是死胡同**：试聊满意后 Web 无任何权重合并 / GGUF / Ollama 导出入口（`src/ftflow/core/model_export.py` 仅 CLI 可用，且 Modelfile 硬编码 ChatML 模板、依赖手动安装 `llama.cpp`）；Web 也无项目删除、重命名、复制或空间清理能力。
7. **对话与工作台割裂，视觉风格偏开发者**：`docs/design/agent-workflow/06-product.md` 定 Chat 为主入口，Web 却默认进 4 步工作台且互不打通；`src/ftflow/agent/planner.py` 默认规则模式强索路径/指标/模型 ID（只认 `qwen/llama/mistral`）、硬编码 `qlora` 与 `local`、训完即 `DONE` 锁死会话；`LlmChatBackend` 存在文本确认死循环及动作路由缺失；`docs/design-system/ftflow-console/MASTER.md` 仍为 8/10 高密度黑客风深色 IDE，且 `web/index.html` 外链 Google Fonts 影响国内首屏加载。

### 1.3 产品核心主张

**`v1.0` 基线（2026-12-26）**：将 `ftflow` 升级为**个人本地 + 自租云卡**的一站式微调平台：用**零术语引导式界面与桌面双击启动**承接小白用户，用**可切换的开发者模式与 G1–G6 独立工程导出**完整保留工程师能力，全程严守确定性执行核心与 R1–R12 安全红线。

**`2026-12-29 战略修订`（双轮驱动）**：在保留小白轻量 Web 引导体验的基础上，将「**外部 Coding Agent 安全执行内核（`SKILL.md` + 裁剪 `--json` / 精简 `/mcp`）+ G1–G6 独立工程交付 + 自租云卡防烧钱管家（FinOps Guard）**」升为对外第一主轴，并按 `阶段 0/M3-C → M4-A → M5 → v2.0（按需 M4-B）` 推进，避开厚重桌面端红海，放大确定性安全控制面与独立工程工厂护城河。

---

## 2 目标、成功标准与反目标

### 2.1 里程碑成功标准（可观察）

> **口径说明**：M1~M3 基线为 macOS/Linux 本地 Web+API（可附薄启动脚本一键打开浏览器）。`2026-12-29 战略修订`：里程碑序列调整为 `M1~M3-A/B → 阶段 0/M3-C → M4-A → M5 → v2.0（按需 M4-B）`；原 M4 拆分为 **M4-A**（跨平台内核 + 系统托盘/浏览器 `--app` + WinGet/`uvx` + WSL2 优先）与 **M4-B**（开源合规就绪后按需 Tauri 2 + SignPath 打包）。「0 次命令行操作」在 M1~M3 指**启动打开 Web 之后**的主微调流程全程无需碰命令行，在 M4-A 指通过托盘/独立窗口到导出全程零终端感知，在 M4-B 指双击安装包零终端感知。
> **规范覆盖留痕（`AGENTS.md §0.2`）**：① 本版 `REQ-ONB-001` 覆盖 `docs/design/agent-workflow/06-product.md` 中 D1（「Chat 为主入口」）的表述，改为「首页双起点分流 + 统一主线，AI 对话作为并列入口与陪跑助手」；D2（「每段一停」）在自动串联流水线中仅保留高成本/不可逆/泄漏风险闸门（R2/R4/R6），普通可逆步骤允许透明自动推进。② 用户已拍板修订 `AGENTS.md §2.6 R11` 与 `§5.3 #6`（允许无嵌套 Docker 的云卡容器实例及未装容器的个人电脑以平台托管隔离 venv 跑正式训练，保留容器模式为推荐默认，并放开 Apple Silicon 大内存本地 LoRA 限制）；`AGENTS.md` 正文已于 2026-12-26 同提交同步修订 `R11` 与 `§5.3 #6`。③ 2026-12-29 战略修订依据 `docs/guide/strategy-and-painpoints-research-2026.md` 同步修订 `AGENTS.md`（基线日期、双轮驱动定位、去 MLflow 规划、M5 `unsloth_trl`+`mlx`、CI 已验 wheel 与 `M3-A/B` 真机待验证项）。

| 里程碑 | 核心目标 | 成功标准 |
| --- | --- | --- |
| **M1** | 小白 SFT 闭环 & 真 Bug 清零 | 未接触过终端/YAML 的用户在 macOS/Linux 打开 Web 后，从「一键示例」或上传 `.xlsx`/`.csv`/`.jsonl` 出发，在 **0 次命令行操作**内完成：画像检查与清洗 → 可视化选型与参数调整 → 服务端持久化一键训练与白话监控 → 多轮流式基座/微调对比试聊（含 Linux 4-bit QLoRA 与 GPU 镜像依赖补齐）→ 导出合并权重 / GGUF（用户确认后按需下载固定版本 + SHA-256 校验的 `llama.cpp` 预编译二进制）/ Ollama，并可在开发者模式一键导出通过 `ftflow verify --standalone` 的工程代码。 |
| **M2** | 「只有一句想法」造数据 & 生态接入 | 仅输入一句话任务目标、无需准备本地文件，即可在 Web 通过两阶段 AI 合成训练数据向导（带预算预估、审批与预览修改）或通过魔搭 / HuggingFace / 公开数据集检索一键导入数据，并无缝汇入同一条训练与导出主线；对话助手支持默认验收条件、选型、远端目标与训后继续评测/导出。 |
| **M3**（M3-A/B 已落地，待真机验收） | 自租云卡小白向导与动态运行适配 | 在 AutoDL / RunPod 云卡（含预装 Docker/Podman 宿主机及无嵌套 Docker 的容器云实例）上，小白从主界面粘贴 SSH 命令完成连通与指纹确认，探测目标环境后由 Agent 与选型器动态决定运行模式（匹配 CUDA 基线的容器或隔离 venv）跑通训练、在本地网页实时观看远端日志与 Loss/显存曲线。 |
| **阶段 0 / M3-C**（`2026-12-29 战略修订`） | M3-C 收口 + 静默翻车防呆 + Coding Agent 零依赖破圈 | 补齐 `REQ-CLOUD-004`（远端导出合并/GGUF 回传与清理确认）与 `REQ-EVAL-103`（SSH 隧道代理远端 GPU Playground），完成 AutoDL/Runpod 真机端到端闭环；`deploy/remote_agent.py` 固化远端侧任务完成/空闲自动关机、自动探测大盘（`/root/autodl-tmp`/`/workspace`）重定向缓存与 `HF_HUB_DISABLE_XET=1`；落地 Chat Template/EOS/`<think>`/全零 `<tool_call>` 嵌入静态安检、导出流强制 FP16 反量化合并与抽样验真、`llama.cpp` 真实 SHA-256、双向换序 LLM Judge；发布零依赖 `skills/ftflow/SKILL.md` + 裁剪 `ftflow --json`（≤4 KB）、配方可选 `report_to` 透传（SwanLab / Trackio）、`PlaygroundPanel` 采纳/修正沉淀数据新版本与纯公式 API vs 微调月度 ROI 回本估算卡。 |
| **M4-A（瘦身先行）**（`2026-12-29 战略修订`） | 跨平台内核 + 轻量托盘分发 + 云卡 FinOps + 文档造数 | 修复 7 类 POSIX 阻塞并建三端 CI；交付 Python 系统托盘 + 自动弹浏览器 / Edge `--app` 独立窗口 + WinGet / Homebrew Cask / `uvx ftflow`（Windows 本地训练定稿：云卡优先 0 MB 下载 → WSL2 推荐 → 原生 Windows CUDA 实验性）；接入极薄云卡 FinOps API 适配器（Runpod REST v2 `stopAt` + AutoDL `autodl.art` + Vast.ai）；交付非结构化文档（PDF/DOCX/MD）→ 数据集工作台（`Docling` 通用 CPU 友好 + 可选 `MinerU 4.5`，章节级切分防泄漏并衔接两阶段合成）。 |
| **M5（主力前移）**（`2026-12-29 战略修订`） | 多引擎跃迁：`unsloth_trl` + `mlx` + RFT + Tool-Calling + VLM | 解除 `core/ports.py` 单引擎与 Spec 单步耦合；新增 `unsloth_trl`（CUDA：DAPO/GRPO 默认 `dapo`、FP16 防失配、RTX 40/50 FP8 RL、NVFP4/MXFP4、TorchAO QAT）与 `mlx`（Apple Silicon `mlx-lm`/`mlx-vlm` 取代 PyTorch MPS）双核心后端（`core/` 零引擎字面量）；交付白话化 RFT 声明式 Grader DSL、Agentic Tool-Calling 一等模板（`role: tool` loss masking + `<think>` 配比与 Thinking Leakage 检测）、VLM 图文闭环 + `libmtmd` 双文件（主模型 + `mmproj`）GGUF 导出 + `valid.jsonl` imatrix 校准量化与导出后自动复测门禁。 |
| **v2.0（护城河放大）**（`2026-12-29 战略修订`） | Safe-AutoResearch + Trace 飞轮 + 精简 `/mcp` + Distill 2.0 + **按需 M4-B** | 落地有限预算过夜循环 Safe-AutoResearch、基座换代一键重训回归套件、可选 FastAPI 精简 `/mcp`（≤8–10 个粗粒度异步工具，L3 必走 R4 审批）、Langfuse / Arize Phoenix / OpenAI-JSONL Trace 导入器（含脱敏检测）及 Distill 2.0（OPD + SDFT）；**M4-B** 在开源合规就绪后按需交付 Tauri 2 + `python-build-standalone` + `uv` + SignPath 免费签名桌面壳。 |

### 2.2 反目标（Anti-Goals：即使技术跑通也视为产品失败）

1. **快乐路径强迫小白碰终端/YAML/内部错误码**：例如在新建、调参、设 Key、看报错、导出模型任一主步骤要求用户敲命令、手改 `project.yaml` 或自行百度 `exit 11`/`exit 18`/`422 body.name`。
2. **破坏独立工程契约或丢弃开发者模式**：为了迎合小白而删除 G1–G6 导出、让生成工程 `import ftflow`、或砍掉代码编辑/漂移解决/`sweep`/CLI 命令预览。
3. **违反 R1–R12 训练安全红线**：例如悄悄强杀在跑训练进程、绕过 R2 泄漏审计直接评测/导出、无确认发起高成本蒸馏/远端训练/删除项目、或把权重/真实数据集/API Key 提交进 git。
4. **把桌面端做成数 GB 的笨重巨石安装包**：强迫只想租云卡的用户在安装阶段下载数 GB 的 PyTorch 与 CUDA 依赖。

---

## 3 非目标（Non-Goals）

以下能力明确不在 `v1.0` 修订路线图（M1~M3-A/B、阶段 0/M3-C、M4-A/M4-B、M5）范围内（条目内另注 v2.0 规划者除外）：

- **多租户 SaaS 平台**：不做账号注册登录、RBAC 权限体系、算力排队 billing、配额计费与公网多用户隔离托管。
- **多机分布式与 K8s 编排**：仅面向单机本机与单台自租云卡（单机多卡仅保留既有参数扩展口，不做集群调度）。
- **重造训练内核与算子**：继续复用并封装开源训练引擎（LLaMA-Factory；M5 接入 Unsloth），不自研 attention/kernel/量化算法。
- **生产 LLM 反向代理网关与多人人工标注平台**：不自研生产反向代理网关或多人标注分发与质检流，生产 trace 仅通过导入器对接 Langfuse / Arize Phoenix / OpenAI-JSONL 导出（v2.0）。
- **重型追踪与编排依赖入控制面**：不将 MLflow（61 个依赖且 3.x File Store 废弃）、SkyPilot 或 dstack 重型编排树引入控制面；实验追踪维持内置 `exp-NNN` 真源 + 配方可选透传 SwanLab / HF Trackio。
- **多机 Ray RL 与 100B+ 超大稀疏 MoE 单卡微调**：不追多机分布式 Ray/Megatron RL 集群与 100B+ 超大稀疏 MoE 单卡微调（留给 `verl` / `SkyRL` / Tinker）。
- **MCP 全量裸露与绕过安全护栏**：不将 26 个内部 `TOOL_REGISTRY` 工具全量塞进 MCP，不向外部 Agent 放开绕过 R4/R6 的同步执行或自由 shell（R3）。
- **高风险打包、原生 Windows 重型栈与停滞依赖**：不使用 PyInstaller `--onefile` 打包侧车，不尝试原生 Windows 全量适配 DeepSpeed / FlashAttn2，不集成已停滞的 DataDreamer / Meta Synthetic Data Kit。
- **真机闭环前横向摊大饼**：在 M3-A/B 真实云卡 GPU 端到端闭环、M3-C 收口与高风险代码债消化前，不无限横向扩张新产品线。
- **Logits 级知识蒸馏**：继续仅做序列级/思维链教师蒸馏（`src/ftflow/runtime/distill.py`；开源/自托管教师 OPD 规划见 v2.0）。

> **`2026-12-29 战略修订`迁出留痕**：原非目标「非结构化文档（PDF / Word / Markdown / TXT）自动抽取为 SFT 问答」已正式移出非目标清单，转入 **M4-A** 正式路线图（`Docling` + 可选 `MinerU 4.5`）。

---

## 4 角色（Personas）

| 角色 | 定位 | 特征与诉求 | 成功判据 |
| --- | --- | --- | --- |
| **P0 小白个人用户（主）** | 非算法背景个人开发者/业务人员/爱好者 | 使用 Windows/macOS/Linux 个人电脑；手里有 CSV/Excel/JSONL 文件，或只有一句话想法；无显卡时租用 AutoDL/RunPod 等云卡；训完想在对话框验证效果、导入 Ollama/GGUF 本地使用、或下载合并后权重。 | 不读引擎文档、不开终端、不改 YAML，完成从零到可用模型导出。 |
| **P1 进阶/开发者用户（保留兼容）** | 算法或应用工程师 | 希望先用向导快速跑通初版，再切换至开发者模式微调代码/配方、做 `sweep` 多模型对比，或导出独立工程交由团队/研发持续优化。 | 一键切开发者模式拿到完整代码、漂移控制、CLI 预览与通过 G1–G6 的独立工程。 |
| **P2 平台 AI 助手（系统角色）** | 受控规划与诊断助手 | 严格遵守 `AGENTS.md §3.5` 与 R3/R4：仅调结构化工具、不拼自由 shell、不持有训练进程；无外部 LLM Key 时退化为确定性规则模式。 | 对话流畅、结论附证据路径、L3 高成本/破坏性动作必经人工确认。 |
| **P3 外部 Coding Agent**（`2026-12-29 战略修订`） | 外部智能体编排入口 | Claude Code / Cursor / Codex / Antigravity 等开发者侧 Coding Agent；通过 `skills/ftflow/SKILL.md` + 裁剪 `ftflow ... --json`（≤4 KB）或可选精简 `/mcp`（≤8–10 个粗粒度异步工具）编排任务，严格受 R1–R12 / R3 / R4 约束，禁止自由拼裸训练 shell。 | 低 token 消耗完成 L1→L2→L3 安全编排，L3 高危动作仅返回 `{job_id, status, approval_id, web_url}` 等待人工审批。 |

---

## 5 核心场景与用户旅程

```mermaid
flowchart TD
    Start["打开 ftflow（M1~M3 一键启动 Web / M4 桌面双击）"] --> Home["首页双起点分流"]
    Home --> PathData["我有数据：上传 Excel / CSV / JSONL 或选内置示例"]
    Home --> PathIdea["我只有想法：输入一句话目标"]
    PathIdea --> Synth["AI 自动合成训练数据（M2 预算审批 + 预览删改）"]
    PathIdea --> Search["搜索魔搭 / HF / 公开数据集并一键导入（M2）"]
    PathData --> DataLab["数据体检、画像、坏行修正、去重与防泄漏（R2）"]
    Synth --> DataLab
    Search --> DataLab
    DataLab --> Compute["算力与硬件选型（本机 / M3 云卡向导）+ 白话参数调整"]
    Compute --> Train["服务端持久化一键训练 + 白话进度曲线 + 自愈审批"]
    Train --> Verify["效果评测白话解读 + 多轮流式对话框对比（含远端 GPU）"]
    Verify --> Export{"拿到结果后怎么用？"}
    Export --> Ollama["一键导出 GGUF / 导入本地 Ollama"]
    Export --> Weights["下载合并后 HF 权重"]
    Export --> Code["开发者模式：保留/导出独立工程代码（G1-G6）"]
```

*图 1：双起点统一微调主线（触发：`REQ-ONB-001`）*

- **场景 S1（有数据 → 本地导出）**：小白打开平台，点击「我有数据，直接微调」，拖入一份客服 FAQ 的 `.xlsx` 表格，在预览表确认提问/回答列 → 看到中文数据画像与重复行提示，一键去重 → 查看白话推荐（显存与耗时估算），切到「平衡」档位 → 点击开始训练，刷新网页后仍能看到进度条与自动刷新的 Loss 曲线 → 训完在多轮流式对话框里同屏对比基座与专属模型 → 点击「一键导入 Ollama」直接本地使用，或下载合并后权重。
- **场景 S2（只有一句想法 → 造数据闭环）**：小白没有数据，点击「我只有想法」，输入「做一个温柔专业的中医养生顾问助手」→ 选择「AI 合成数据」（填入条数、风格示例与预算上限，确认费用估算后生成，并在网页抽查删改）或「搜索公开数据集」（按许可证过滤、预览前 20 行并一键转换导入）→ 无缝进入 S1 的同一条选型、训练、验证与导出流程。
- **场景 S3（无显卡笔记本 → 自租云卡全流程）**：小白笔记本没有独立显卡，从主界面一级入口「算力与云卡」粘贴 AutoDL/RunPod 的 SSH 命令并填入密码或密钥 → 一键探测连通并看到 GPU 型号/显存/磁盘卡片（确认指纹）→ 选定云卡作为算力目标，以 GPU 容器镜像发起训练 → 在本地网页实时查看远端日志与曲线 → 训完直接在云卡上拉起远程在线试聊验证效果 → 云端执行权重合并或 GGUF 量化并回传下载。
- **场景 S4（零基础首次试水）**：首次进入无任何项目且手头无素材的小白，点击「一键试用示例数据」，10 分钟内用 ≤1B 轻量模型走完数据检查、选型、训练、试聊与导出说明全流程。
- **场景 S5（小白转开发者优化）**：初版模型验证满意后，用户切换至「开发者模式」，查看并受控编辑生成代码、解决 Spec ↔ 代码漂移、发起多模型 `sweep` 对比，或导出完全脱离平台运行的独立工程（G1–G6）。

---

## 6 功能需求

> 所有需求遵循 `AGENTS.md §6.2` EARS 句式（`当 <触发>，系统应 <行为>，以便 <价值>`），ID 格式为 `REQ-<域>-<序号>`，并标注归属里程碑 `[M1]`~`[M5]`。

### 6.1 入门引导、设置中心与项目管理（M1）

- **REQ-ONB-001 [M1]**：当用户首次打开首页或新建任务时，系统应展示「我有数据，直接微调」与「我只有想法，AI 帮我规划和造数据」双起点分流卡片（并附「一键试用示例数据」入口），并让后续步骤按「准备数据 → 选型配置 → 训练监控 → 评测验证 → 导出使用」的自然顺序呈现，以便小白无需理解工程术语即可顺畅起步。
- **REQ-ONB-002 [M1]**：当用户浏览 Web 界面时，系统应默认启用清爽的亮/暗双主题引导式界面（使用本地打包/系统字体，移除外部 Google Fonts 网络阻塞），将界面主流程文案去术语化，并提供一键开关以展开/折叠包含工程代码、漂移解决、`sweep` 与等价 CLI 命令的「开发者模式」，以便新手不被高密度黑客风仪表盘与术语吓退，同时完整保留进阶能力。
- **REQ-ONB-003 [M1]**：当用户打开 Web「设置中心」时，系统应支持可视化配置并校验对话 LLM API、蒸馏教师 API、评测打分（LLM Judge）API 的服务商/地址/模型/密钥，以及 ModelScope / HuggingFace 令牌、国内镜像地址与模型缓存根目录；所有密钥输入必须使用掩码文本框并与控制面鉴权 Token 明确区分隔离，凭据仅存于受忽略本地配置或环境变量/系统凭据库且严禁写入 git、`jobs.db` 的 `argv` 与日志，`[默认裁决]` M1 默认采用工作区受忽略/用户目录 `0600` 本地机密配置文件（兼容 headless Linux 与 macOS，且 Web 与 CLI 共享读取，避免 `-e HF_TOKEN=...` 泄露至 `jobs.db`），M3/M4 在可用桌面环境及 SSH 密码场景接入系统 `keyring`，以便用户无需重启服务或手写环境变量即可完成配置。
- **REQ-ONB-004 [M1]**：当用户访问 Web「环境体检」页或遇到运行环境缺失时，系统应将 `src/ftflow/core/doctor.py` 的检查项通过 API 可视化呈现为可读健康卡片（标注通过/警告/缺失原因与下一步操作），并在满足 R1/R4/R7 守卫（无在跑任务 + 人工确认）前提下提供一键安全修复与缺失组件安装指引，以便小白自己定位并解决环境问题。
- **REQ-ONB-005 [M1]**：当用户创建或管理项目时，系统应支持输入中文显示名并自动映射为合法内部 slug（兼容现有 `^[a-z][a-z0-9-]{1,38}$` 约束），同时在 Web 提供重命名显示名、复制项目配置、查看磁盘占用、清理历史 checkpoint 以及带二次确认与 R1/R6 运行中锁校验的项目删除能力；`[默认裁决]` 删除采用受 R4 审批记录保护的二阶段策略（移入可恢复回收站 / 彻底删除），彻底删除时 `agent/audit/` 只增不删（`AGENTS.md §6.7 #6`），并对 `state/jobs.db` 与 `state/chat.db` 中旧记录标记已删除/归档、禁止同 slug 新项目静默继承历史记录，以便用户完整掌控本地项目生命周期与磁盘空间。

### 6.2 现有代码库致命断点与真 Bug 清零（M1）

- **REQ-FIX-001 [M1]**：当用户通过 `templates/project/eval.py.tpl` 或 `templates/project/serve/app.py.tpl` 对微调后的模型（尤其 QLoRA 产物）执行评测或在线试聊时，系统应按当前硬件与训练方法自动选择 `bf16`/`fp16` 或 4-bit 量化加载基座而非默认 fp32，并在 M1 同步放宽 `src/ftflow/core/verify.py` G4 校验以支持 PEP 508 平台条件标记（如 `; sys_platform == "linux"`，保留 `==` 精确锁版本）、在 `templates/project/requirements.txt.tpl` 加入 Linux 条件 `bitsandbytes`，同时将 `docker/ftflow-train-gpu.Dockerfile` 缺失依赖（`bitsandbytes` / `flash-attn` / `liger-kernel`）补齐提前至 M1，以便杜绝「训练成功但评测/试聊立刻 OOM」。
- **REQ-FIX-002 [M1]**：当系统在离线或国内环境解析已拉取的 ModelScope 模型快照时，系统应统一 `src/ftflow/core/models.py`（`<workspace>/cache/models/<Org--Name>/snapshots/<rev>`）与 `templates/project/eval.py.tpl`、`templates/project/serve/app.py.tpl` 的缓存路径查找规则，以便复用已下载权重而不触发二次联网卡死。
- **REQ-FIX-003 [M1]**：当用户创建项目或点击「应用推荐」时，系统应修复 `web/src/components/NewProjectModal.tsx` 硬编码 `method="qlora"` 绕过后端 `auto_method` 探测的问题，并修复 `src/ftflow/core/generator.py` 的 `apply_recommendation` 未写回 `model.id`、遗漏 `scheduler` 与 `warmup_ratio` 的缺陷，以便 Mac/MPS 与推荐选型结果真实落盘生效。
- **REQ-FIX-004 [M1]**：当系统画像中文数据或执行质量过滤时，系统应修复 `src/ftflow/core/profile.py` 固定按 `chars/4` 估算中文 token（低估 2–4 倍导致 `cutoff_len` 偏小）的问题，并按数据分布给出可调整的长度阈值而非默认 `max_chars=2048` 静默丢弃长样本/思维链样本，以便中文训练不截断或误删高质量数据。
- **REQ-FIX-005 [M1]**：当系统以容器模式启动本地或远端训练任务时，系统应补齐 `--name ftflow-<job_id>`、统一本地容器训练的 `.container` 任务类型标记，并为本地容器训练挂载模型缓存目录与 Hub 环境变量，以便 `stop` 能优雅停止容器无残留且容器内可直接复用本地模型缓存。
- **REQ-FIX-006 [M1]**：当训练触发 OOM 或异常退出时，系统应扩大 `src/ftflow/supervisor/recovery.py` 的日志扫描窗口并结合结构化错误报告识别多行 traceback 中的 OOM；同时修复白名单耗尽时 `decide_approval` 批准为空操作（no-op）的缺陷，以便自愈审批真正对应可执行的降显存/换方法方案。
- **REQ-FIX-007 [M1]**：当用户使用体检、对话或推荐卡片时，系统应统一 `src/ftflow/core/doctor.py`（`.cache`）与 `src/ftflow/core/workspace.py`、`src/ftflow/core/models.py`（`cache`）的模型缓存目录口径，修复 `web/src/components/ChatView.tsx` 首次创建会话即 `failed` 时跳过报错展示的 Bug，修复 `web/src/components/RecommendCard.tsx` 将备选方案/提示/成功 diff 误渲染为红色 `.errors` 列表的 UI Bug，并修复 `web/src/components/PlaygroundPanel.tsx` 手动刷新无法从 `starting` 回落至 `stopped` 及 `web/src/components/EditConfirmCard.tsx` 重复确认按钮的问题。

### 6.3 有数据上传与可视化数据工作台（M1）

- **REQ-DATA-201 [M1]**：当用户在上传向导提交数据时，系统应在现有 CSV/JSON/JSONL 流式上传与交互式列映射基础上新增 Excel（`.xlsx`）解析支持，并提供可下载的标准数据模板与内置示例数据集一键加载，以便小白可直接复用业务表格或零准备试跑。
- **REQ-DATA-202 [M1]**：当数据导入完成后，系统应在 Web 数据工作台完整渲染 `reports/profile.json` 画像（总样本数、字符与估算 token 分布、重复/过短/过长/坏行数量及健康提示），以便用户直观确认数据质量后再开训。
- **REQ-DATA-203 [M1]**：当用户检查已导入数据时，系统应支持在浏览器内分页抽样预览样本、定位查看被拒绝的坏行（`import.json`）、在线编辑或删除单条记录，并提供一键自动去重与可视化处理 R2 训练/评测重叠泄漏的操作；`[默认裁决]` 一切编辑与删除均写入 `datasets/source/raw.jsonl` 的新版本快照（旧版本只读保留）并重跑 `build_data.py` 与 R2 审计，严禁直接手改 `datasets/validated/test.jsonl`（严守 R2 只读隔离与 `AGENTS.md §6.7 #2` 不可变版本），一键去重默认优先保留 `test` 集样本、剔除 `train`/`valid` 中重复或近似样本，以便用户无需回本地改 CSV 即可安全完成数据清理。
- **REQ-DATA-204 [M1]**：当用户上传样本数过少的数据集（如 `< 3` 条或低于推荐阈值）时，系统应在导入与构建前给出清晰的中文提示与最小切分建议，避免静默产出空 `valid`/`test` 分片并在后续 R2 审计阶段报退出码 11。

### 6.4 「只有一句想法」造数据与三方生态接入（M2）

- **REQ-ECO-001 [M2]**：当用户选择「我只有想法」并进入 AI 合成数据向导时，系统应复用 `src/ftflow/runtime/distill.py`，`[默认裁决]` 采用**两阶段合成**：阶段 1 由 1 句目标生成并供用户预览/删改种子问题列表，阶段 2 基于确认后的种子调用教师模型（可设期望风格、目标条数与预算上限），经离线费用预估与 R4 审批后执行生成，支持网页预览/删改样本并一键打包进入训练管线；同时修复 `distill.py` 中 `budget.usd` 与人民币（CNY）混算（`[默认裁决]` 扩展显式 `currency` 字段并兼容旧 `budget.usd` 迁移，不跨币种混算；未收录 `PRICE_TABLE` 的 `anthropic` 或自定义接口支持用户填写单价或仅按 token 限额 + R4 确认）、LLM-as-Judge 费用漏算进预算、以及默认 `include_reasoning=True` 静默丢弃非推理教师全部样本的问题，以便无数据用户安全可控地造出可用训练集。
- **REQ-ECO-002 [M2]**：当系统拉取基础模型时，系统应同时支持 ModelScope 与 HuggingFace（含国内镜像地址与私有模型 Token）双模型源，并通过后端任务与事件流向 Web 实时报告下载进度、速率、剩余时间与本地缓存状态，以便用户清晰感知数 GB 模型下载过程而非看似卡死。
- **REQ-ECO-003 [M2]**：当用户寻找现成公开数据时，系统应接入魔搭（ModelScope Datasets）、HuggingFace Datasets 及可扩展的公开数据集平台适配器（支持按关键字检索、许可证过滤并沿用 `LICENSE_DENY` 护栏、查看来源/规模/前 20 行样本预览，并一键转换格式导入为标准训练数据，复用并补齐 `src/ftflow/api/routes_data.py` 现有搜索/采集/切分接口），以便「只有想法」的用户也能快速复用高质量公开数据。
- **REQ-ECO-004 [M2]**：当用户使用 AI 对话助手（`src/ftflow/agent/planner.py` + `web/src/components/ChatView.tsx`）时，系统应允许不提供本地 `data_path` 而直接分流至造数据/搜数据流程，并为小白自动填入默认验收条件（例如「测试集基座对比指标 + 对话框人工体验通过」，允许进阶修改，避免强索 `loss < 2.0`），将硬件选型器注册进 `TOOL_REGISTRY` 并接入 staging 链（消除默认硬编码 `qlora` 与 `local`），支持绑定远端 GPU 目标部署卡片，修复 `LlmChatBackend` 文本确认死循环及缺失的 `edit_code`/`status`/`stop`/`logs`/`diagnose` 路由，并解除训练完成后即锁定 `DONE` 的限制（`[默认裁决]` 保留历史终态审计记录，在 M2 ADR 明确允许从 `DONE` 进入受控后置动作或新子回合迁移并补充状态图，以满足 `AGENTS.md §6.3`）以支持继续对话发起评测、试聊与导出。
- **REQ-ECO-005 [M2]**：当用户在对话助手与图形工作台之间切换时，系统应支持在对话内嵌入数据拖拽上传与关键交互卡片，并为对话生成的项目、运行任务、评测报告与导出结果提供一键深链跳转，以便两条体验无缝融合而非彼此孤岛。

### 6.5 去术语化选型、可视化配置与训练监控自愈（M1）

- **REQ-SEL-101 [M1]**：当用户选择基础模型时，系统应提供扩展后的主流开源模型目录（覆盖 Qwen、DeepSeek、Llama、Gemma、GLM 等常见系列，按轻量试水/均衡实用/高性能分级，标注参数规模、显存门槛、预计下载体积、中文能力与本地已缓存标识），同时保留手动输入任意魔搭/HF 模型 ID 的入口，并按已拍板的 R11/MPS 修订策略解除 `src/ftflow/core/selector.py` 对 Apple Silicon 统一内存机器的 `MPS_MAX_BASE_B = 1.0` 冒烟上限（按 `memory_gb * 0.6` 预算推荐 LoRA，仍禁止 MPS 下选择 QLoRA/`bitsandbytes`），以便小白能看懂并选对适合自己硬件的模型。
- **REQ-SEL-102 [M1]**：当系统生成硬件推荐时，系统应在 Web 以白话解释推荐理由（预计显存占用、相对显卡余量、预估耗时），并支持用户直接切换备选推荐、更换基础模型及通过直觉控件调整参数（`[默认裁决]` 「速度优先 / 平衡 / 效果优先」预设档位默认仅调整训练方法与超参如轮数/上下文长度，更换基础模型须由用户显式点击备选卡片或确认；若检测到 recipe 已被手改，必须走 `src/ftflow/core/drift.py` 的冲突确认提示而非静默覆盖），所有修改同步校验并写回 `project.yaml` 与 recipe，彻底消除「请手动编辑 YAML」死胡同。
- **REQ-RUN-101 [M1]**：当用户点击「一键开始（自动串联）」时，系统应将流水线编排状态持久化至服务端 SQLite 控制面（替代目前仅活在浏览器内存中的前端状态机），`[默认裁决]` 不仅覆盖浏览器刷新/切页/关闭标签页，还须支持在 `ftflow web` 进程重启后经幂等状态机恢复或交由 `supervisor/daemon.py` 继续推进（绝不重复提交已完成阶段），严格按 R2/R4/R6 顺序推进。
- **REQ-RUN-102 [M1]**：当训练任务运行中时，系统应在 Web 展示中文状态标签、可视化进度条（当前 Epoch/总 Epoch、步数、剩余时间 ETA）、随训练自动刷新的 Loss/显存折线图（含悬停读数与 eval_loss 叠加），并基于 `src/ftflow/supervisor/monitor/rules.py` 输出中文健康解读（如「损失稳步下降，训练正常」「loss 波动偏大」「疑似过拟合」「显存接近上限」），以便小白一眼看懂训练是否正常。
- **REQ-RUN-103 [M1]**：当监控或自愈触发越界审批时，系统应将 `GET /api/projects/{name}/jobs/{job_id}/events` 信号流与 `POST /api/projects/{name}/jobs/{job_id}/heal/decision` 审批流接入 Web 前端，以清晰卡片列出具体证据与可选恢复方案（降低精度、切为 QLoRA、缩短上下文长度、切换更小模型）；`[默认裁决]` 涉及修改精度/方法/模型时明确提示「按 R8/R9 不可续训旧 checkpoint，须新建 `exp-NNN+1` 运行」，且提供「仅应用配置」与「应用并立即重跑」两个显式选项，未获确认前绝不自动发起多 GB 下载或高成本远端重启。
- **REQ-RUN-104 [M1]**：当用户查看训练日志或遭遇错误时，系统应提供带自动滚动开关、关键字筛选、错误行高亮与一键下载的日志面板，并将错误提示以醒目可关闭的就近反馈/通知展示（附带直达对应任务日志或数据修复页的快捷按钮，默认收起内部 HTTP 状态码与退出码，展开可查技术细节）。

### 6.6 效果评测与对话框在线验证（M1 & M3）

- **REQ-EVAL-101 [M1]**：当用户查看评测报告或发起评测时，系统应为 `loss`/`ppl`/`char_f1` 等指标提供中文含义、升降优劣方向与综合改进结论（高亮提升最明显与退步的典型样例），放宽 `templates/project/eval.py.tpl` 默认 48 token 的截断上限并支持多轮对话评测，且提供可选的大模型自动打分（LLM Judge，需预算/费用确认并复用设置中心配置）。
- **REQ-EVAL-102 [M1]**：当用户进入「在线试聊（Playground）」时，系统应支持**多轮对话历史、流式输出（SSE）**、同屏「原始基座 vs 我的微调模型」对比、下拉切换任意历史训练版本（`exp-NNN`）、一键从测试集抽题对比及导出对比记录，并保留空闲超时自动释放显存与 R6 锁冲突一键引导恢复能力。
- **REQ-EVAL-103 [M3]**：当训练任务运行在远端自租云卡时，系统应支持直接在远端 GPU 上按需拉起推理服务并经安全通道代理至本地 Web 在线试聊页面（同样执行 R6 独占锁与空闲自动停服），以便无本地显卡的小白也能流畅验证云端 7B+ 微调模型。

### 6.7 模型导出与独立工程保留（M1）

- **REQ-EXP-101 [M1]**：当模型验证满意后，系统应在 Web 新增「导出与使用」页（为 `src/ftflow/core/model_export.py` 补齐 REST API、后台任务进度与前端界面），支持选择任意 `exp-NNN` adapter 并一键执行：① 导出**合并后 HF 权重**（提供下载或打开本地目录，并保留 R5/R12 `git check-ignore` 防误提交护栏）；② 导出 **GGUF 量化文件**（如 `q4_k_m`/`q8_0`/`f16`）；③ **一键导入本地 Ollama**（附可复制测试命令与 LM Studio / Cherry Studio 等桌面工具接入指引）。
- **REQ-EXP-102 [M1]**：当系统导出 Ollama Modelfile 或执行 GGUF 转换时，系统应根据基础模型架构自动匹配正确的对话模板（取代硬编码 `<|im_start|>`/`<|im_end|>` ChatML），并在用户首次导出确认后按需下载**固定版本 + SHA-256 校验**的官方预编译 `llama.cpp` 二进制至平台缓存（严格遵守 ADR-0023 禁隐式未校验下载原则），以便非 Qwen 模型导出不乱码、小白零配置无需手工编译 C++ 工具。
- **REQ-EXP-103 [M1]**：当用户切换至开发者模式时，系统应完整保留现有独立训练工程导出（`ftflow export` + `ftflow verify --standalone` G1–G6 校验，补齐 Web 可视化触发入口）、工程文件受控编辑与漂移解决、多模型 `sweep` 对比及等价 CLI 命令预览。

### 6.8 自租云卡小白向导与动态运行适配（M3）

- **REQ-CLOUD-001 [M3]**：当用户打开 Web 主界面一级入口「算力与云卡」时，系统应提供面向 AutoDL / RunPod / 通用 Linux 云主机的接入向导：支持直接粘贴标准 `ssh -p <port> <user>@<host>` 命令自动解析地址/端口/用户，支持 SSH 密码（`[默认裁决]` 优先采用**一次性密码登录注入生成的 SSH 公钥**以保留现有 OpenSSH `BatchMode=yes` / ControlMaster / `~/.ftflow/known_hosts` 传输层；密码仅驻内存或系统凭据库，绝不明文落盘或进日志）或本地密钥文件选择，可视化展示首次主机指纹确认（继续严守 `AGENTS.md §2.4 #5` 与退出码 18），并以卡片显示远端 GPU 型号、显存、可用磁盘、CUDA 与容器引擎就绪状态。
- **REQ-CLOUD-002 [M3]**：当系统在本地或远端准备运行训练与构建任务时，系统应**不硬编码固定单一 CUDA 版本或假定目标机一定有嵌套 Docker**，而应先探测目标环境（NVIDIA 驱动/最高 CUDA 版本、GPU 架构、Docker/Podman 可用性、预装 Python/PyTorch/CUDA 与可用磁盘），再由 **Agent 与环境选型器动态决策**执行方案（Docker 或 Podman 双引擎抽象 + 匹配驱动 CUDA 的镜像/wheel，或针对 AutoDL/RunPod 等无嵌套 Docker 云卡容器实例选用平台托管的隔离 venv，容器模式仍作推荐默认）；决策仅输出结构化执行计划并经确定性 Runtime 执行（严守 `AGENTS.md §2.6 R3`；`docker/ftflow-train-gpu.Dockerfile` 的 `bitsandbytes`/`flash-attn`/`liger-kernel` 补齐已在 M1 `REQ-FIX-001` 完成）。
- **REQ-CLOUD-003 [M3]**：当远端 detached 训练任务运行中时，系统应通过远端 Agent 周期增量回传或受控拉取通道向本地 Web **实时呈现日志尾、Loss/显存曲线与监控告警**（闭合 `AGENTS.md §1.3` 待验证项）；并在检测到远端 Agent 代码指纹漂移时，在 Web 提供一键安全升级入口。
- **REQ-CLOUD-004 [M3]**：当用户在远端云卡完成训练并申请导出合并权重或 GGUF 时，系统应支持直接在远端云卡执行合并与量化转换后仅回传最终目标文件（附 SHA-256 校验与进度展示）；`[默认裁决]` 校验下载成功后 UI 提示用户是否一键清理云端临时导出产物以释放系统盘（不静默删除，符合 `AGENTS.md §2.3 #3` / R4），以便节省带宽并避开本地笔记本磁盘/内存不足。

### 6.9 Windows 原生跨平台与桌面安装包（M4）

- **REQ-XPLAT-001 [M4]**：当系统运行在 Windows、macOS 或 Linux 时，系统应将 `src/ftflow/core/locks.py`（POSIX `fcntl.flock`）、`src/ftflow/supervisor/`（`os.killpg`/`SIGTERM`/`ps` 进程组与僵尸检测）及工程模板启动脚本（新增跨平台 Python 启动入口并保留 `launch.sh` 兼容）重构为跨平台实现，并在三端通过对应测试门禁，同时保持 G1–G6 独立契约不破损。
- **REQ-XPLAT-002 [M4-A / M4-B]**：`2026-12-29 战略修订`拆分为两档——**M4-A** 交付 Python 系统托盘 + 自动弹浏览器 / Edge `--app` 独立窗口 + WinGet / Homebrew Cask / `uvx ftflow` 分发；**M4-B（按需后置）**在开源合规就绪后基于 **Tauri 2 + `python-build-standalone` + `uv` + SignPath 免费签名**（严禁 PyInstaller `--onefile`）打包输出 Windows（`.exe`/`.msi`）、macOS（`.dmg`）与 Linux（`.AppImage`/`.deb`）安装包。两档均须无黑框终端直达主界面，关闭窗口/退出应用时仅安全回收控制面或提示确认，严格遵循 R1 不强杀后台正在运行的训练任务。
- **REQ-XPLAT-003 [M4]**：当用户首次打开桌面安装包时，系统应区分「仅使用云端算力」与「本机训练」两条引导：仅连云卡用户跳过任何本地 PyTorch/CUDA 下载；需要本机训练时（依已拍板的 R11 修订策略，未装容器的个人电脑允许以平台托管隔离 venv 执行正式训练，有容器引擎时仍优先推荐容器模式），由引导向导探测本机环境并在隔离目录一键安装对应硬件版本的训练环境，可视化展示下载进度与失败重试。

### 6.10 进阶训练能力扩展（M5）

- **REQ-ADV-001 [M5]**：当用户在消费级显卡上选择更省显存的加速后端时，系统应按 `AGENTS.md §3.3` 新增独立 **Unsloth** Adapter（含能力声明矩阵与契约测试），不在 `core/` 写入任何引擎分支字面量。
- **REQ-ADV-002 [M5]**：当用户需要偏好对齐或推理强化训练时，系统应在完成 ADR 与 Spec 升级后扩展 Canonical Spec、数据格式校验（如 `chosen/rejected` 偏好对、可验证奖励任务）、推荐器与训练模板以支持 **DPO** 与 **GRPO**。
- **REQ-ADV-003 [M5]**：当用户需要微调视觉理解模型时，系统应扩展数据上传与预览（图文对/图片目录安全校验）、推荐显存公式、训练模板、评测与在线试聊输入（支持传图），以支持主流 **多模态视觉模型（VLM）** 微调。

---

## 7 非功能需求（NFR）

| 编号 | 类别 | 要求与可验证判据 |
| --- | --- | --- |
| **NFR-01** | 离线与国内可用性 | Web 首屏渲染禁止依赖外部 CDN 字体/脚本（断网或屏蔽 Google Fonts 时 `< 2s` 正常渲染）；模型/数据集源支持国内镜像切换。 |
| **NFR-02** | 安全与凭据保护 | API Key、Hub Token、SSH 密码严禁写入仓库、项目文件、命令凭证 `cmd.json` 或日志；SSH 密码仅入系统凭据库（keyring）或内存会话；控制台鉴权 Token 默认关闭仅绑 `127.0.0.1`，暴露非本地地址时强制启用且输入掩码显示。 |
| **NFR-03** | 安全红线与契约回归 | R1–R12 红线、G1–G6 独立契约与 `scripts/fitness_check.sh` 在 M1~M5 每一次提交保持退出码 0；绝不出现 `core/` 反向依赖或引擎字面量泄露。 |
| **NFR-04** | 大文件与内存边界 | `.xlsx`/`.csv`/`.json`/`.jsonl` 上传采用流式落盘与内存上限控制（默认 100 MiB，可配置上调）；模型导出与下载采用流式分块传输与 SHA-256 校验，禁止全量读入内存。 |
| **NFR-05** | 可观测与幂等 | 补齐现有 API 幂等性缺口（`routes_targets`、`routes_code`、`recommend/apply` 等写操作统一落实 `Idempotency-Key`）；所有 SSE 通道带 15s 心跳保活、游标断线重连与有限退避。 |
| **NFR-06** | 兼容性与迁移 | 对 `project.yaml` 与 SQLite schema（`jobs.db`/`chat.db`）的新增字段默认向后兼容；破坏性变更必附 ADR、版本号递增与迁移函数（`AGENTS.md §3.2 #4`）。 |
| **NFR-07** | 安装包体积控制 | M4 桌面壳安装包（含便携控制面 Python Sidecar、不含 PyTorch/CUDA/模型权重）目标体积控制为轻量级（不因打入训练环境而膨胀至数 GB）。 |
| **NFR-08** | 自动化质量门禁 | M1 起逐步补齐前端核心用户旅程自动化验证（构建 `tsc --noEmit` + 关键交互 E2E）；后端单测、ruff、mypy 全绿。 |

---

## 8 架构方案选型、数据与契约边界

### 8.1 桌面端与跨平台演进方案对比（已选：方案 A，`2026-12-29 战略修订`细化为 A1 → A2）

> **签名与分发核验现实（2026-12-29 官方核验）**：① Microsoft Artifact Signing（`$9.99/月`）个人开发者认证**仅限美国与加拿大（排除中国大陆）**；② 微软自 **2024 年起取消 EV 证书即时 SmartScreen 信誉**，Windows 11 开启 Smart App Control（SAC）会硬拦截未签名应用；③ **macOS 15+ 取消右键绕过 Gatekeeper**，须 `$99/年` Apple Developer 公证；④ 直接竞品 Kiln AI 采用 Python 系统托盘 + 内嵌 Uvicorn + 浏览器分发。

| 方案 | 做法 | 优点 | 权衡 | 结论 |
| --- | --- | --- | --- | --- |
| **方案 A1（M4-A 先行 / 已拍板）** | 完成 Windows 7 类 POSIX 阻塞重构后，交付 **Python 系统托盘 + 自动弹浏览器 / Edge `--app` 独立窗口 + `uvx ftflow` / WinGet / Homebrew Cask**（Windows 本地训练：云卡优先 0 MB → WSL2 推荐 → 原生 CUDA 实验性） | 100% 复用现有 Web+API；绕过浏览器下载 MOTW SmartScreen 蓝屏与个人签名门槛；避开 WebKitGTK/WKWebView 三端兼容泥潭；交付最快且把研发主力前移给 M5 | 非单文件 `.exe`/`.dmg` 原生壳形态 | **2026-12-29 拍板先行** |
| **方案 A2（M4-B 按需后置）** | 开源合规就绪后演进为 **Tauri 2 + `python-build-standalone` + `uv`**（严禁 PyInstaller `--onefile` 防 Defender 误报与冷启动慢），配合 **SignPath Foundation 免费代码签名**打包 Win/macOS | 轻量桌面壳体（约 10 MB 壳体级）、双击零终端、免自费购买受限商业签名证书 | 依赖开源合规资格审核与跨平台打包 CI 维护成本 | **按需后置至 v2.0 周期** |
| **方案 B** | 从 M1 第一步就搭建 Rust/Tauri 桌面工程并重构跨平台锁，所有功能直接在桌面客户端里开发 | 第一天即是桌面双击形态 | 前期被跨平台打包、WebView 差异、签名与 Sidecar 保活分散大量精力，小白核心闭环显著延期 | 未选 |
| **方案 C** | 节奏同方案 A，但 M4 改用 Electron 打包桌面壳 | 纯 JS/TS 工具链无需 Rust、三端浏览器内核渲染完全一致 | 安装包增加约 150 MB，常驻内存占用显著高于 Tauri | 未选 |

### 8.2 分层与契约边界

继续严格遵守 `AGENTS.md §3.1` 三平面与 §6.7 生成物目录契约，不破坏现有分层：

- 控制面：`web/` → `src/ftflow/api/` → `src/ftflow/core/`；`src/ftflow/agent/`、`src/ftflow/supervisor/` → `src/ftflow/core/`。
- 执行面：`src/ftflow/runtime/`、`src/ftflow/adapters/` 实现 `core/` 所需能力（M3 新增容器引擎抽象层、M5 新增 Unsloth Adapter 均留在 `adapters/`）。
- 支撑层：`src/ftflow/deploy/` 负责云卡 SSH、容器派发与远端 Agent 通信（不反向 import `supervisor/`）。
- 独立生成物：`projects/<name>/` 与 `ftflow export` 产出严守 G1–G6；所有平台设置、模型下载状态、搜索/提案/审批/审计均落于 `<workspace>/` 下对应平台目录，不污染生成工程。
- 统一错误协议：所有新增 REST API 继续返回 RFC 9457 Problem Details（含统一 21 退出码与可读 `hint`），前端负责将技术码折叠在「查看技术细节」中，面向小白默认展示白话原因与一键修复按钮。

### 8.3 决策归属清单（用户拍板 vs 留给后续技术设计/实现者决定）

**已由用户明确拍板：**
1. 部署与算力形态：个人本地 + 自租云卡（AutoDL / RunPod 等），不做多租户 SaaS。
2. 输入起点：「已有表格或问答文件（含 Excel）」与「只有一句想法（AI 合成 + 魔搭/HF/公开数据集）」。
3. 出口形态：对话框在线验证 + 导出到本地直接用（Ollama/GGUF）+ 下载合并后权重 + 保留现有独立工程代码。
4. 入口组织：首页双起点分流 + 统一主线，开发者工具全部保留并默认折叠进开发者模式。
5. 跨平台与启动：纳入 Windows 原生跨平台与双击桌面安装包（零终端感知）+ 清爽亮/暗双主题引导式界面。
6. 训练能力范围：M1~M4 专注 SFT 极致体验，M5 纳入 Unsloth、DPO/GRPO 与 VLM。
7. 演进与文档方案：采用方案 A（2026-12-26 基线为 Tauri 渐进套壳，按 M1~M5 写入 `docs/spec/prd-v1.0.md`；`2026-12-29 战略修订`细化为 **A1（M4-A 托盘 / 浏览器 `--app` / WinGet / `uvx`）→ A2（M4-B Tauri 2 + `python-build-standalone` + `uv` + SignPath 按需后置）**，里程碑序列调整为 `M1~M3-A/B → 阶段 0/M3-C → M4-A → M5 → v2.0（按需 M4-B）`）。
8. **运行与容器红线（`OQ-08`）**：修订 `AGENTS.md §2.6 R11` 与 `§5.3 #6`（已于 2026-12-26 同步更新 `AGENTS.md`）——允许无嵌套 Docker 的云卡容器实例（AutoDL/RunPod 等）及未装容器的个人电脑使用平台托管的隔离 venv 跑正式训练（容器模式仍保留为推荐默认），并放开 Apple Silicon 大内存本地 LoRA 限制（仍禁 MPS 下 QLoRA）。
9. **CUDA 基线与镜像策略（`OQ-09`）**：不固定写死单一 CUDA 版本或单一镜像策略；改为探测目标环境后由 Agent 与环境选型器动态决策（匹配宿主机驱动 CUDA、容器引擎或隔离 venv，严格输出结构化计划交由确定性 Runtime 执行，遵守 R3）。
10. **M1 QLoRA 4-bit 与 GPU 镜像依赖（`OQ-10`）**：提前到 M1 一步到位——放宽 `verify.py` G4 支持 PEP 508 平台条件标记引入 Linux `bitsandbytes`，并同步在 M1 补齐 `docker/ftflow-train-gpu.Dockerfile` 缺失依赖，确保 QLoRA 训完即刻可 4-bit 评测与试聊。
11. **`llama.cpp` 分发策略（`OQ-01`）**：M1 Web 一键导出 GGUF 采用「用户首次导出确认后，按需下载**固定版本 + SHA-256 校验**的官方预编译 `llama.cpp` 二进制至平台缓存」（兼顾小白零配置与 ADR-0023 禁隐式未校验下载约束）。

**留给后续 ADR / 技术设计与实现者决定：**
1. 亮/暗双主题的具体色板、图标库选型（遵守 `MASTER.md` 禁止 emoji/纯文本图标原则）与前端路由方案（维持零依赖或引入轻量路由/状态库，需过 R4 依赖审批）。
2. 服务端持久化一键串联流水线的存储表结构（扩展 `state/jobs.db` 或独立表）。
3. Docker 与 Podman 双引擎抽象接口、探测驱动的动态 CUDA/venv 决策规则与远端 `ftflow-agent` 增量日志/曲线传输协议（拉取 vs 推送）。
4. Tauri + 便携 Python Sidecar 的构建流水线、端口分配握手与自动更新机制。
5. M5 Unsloth 与 DPO/GRPO/VLM 对应的 Spec 字段扩展与迁移函数细节。

---

## 9 异常与降级策略

### 9.1 面向小白的错误展示契约

- 所有前台错误提示采用**三段式**：① 白话结论（发生了什么）→ ② 下一步建议或一键修复按钮（如「去设置 API Key」「停止试聊并重试训练」「查看日志定位」）→ ③ 可折叠「技术详情」（HTTP 状态、内部退出码、关联 ID、日志路径）。

### 9.2 关键降级路径

| 异常/缺失场景 | 降级行为 |
| --- | --- |
| **未配置外部 LLM API Key** | 图形工作台与所有核心微调流程 100% 正常可用；对话助手退化为确定性规则模式并显式告知（不静默假装已接通大模型）；AI 合成数据与 LLM Judge 在 UI 提示前往「设置中心」配置密钥。 |
| **本机无独立显卡（CPU-only 或低显存笔记本）** | 选型器清晰告知本机硬件限制，引导两个出口：① 一键切换到「算力与云卡」连接 AutoDL/RunPod；② 显式确认后使用极小模型在本机跑 CPU 冒烟体验。 |
| **HuggingFace 直连超时/受限** | 自动提示并支持一键切换国内镜像源或改为从魔搭（ModelScope）拉取同款模型。 |
| **云卡训练期间本地断网或关机** | 云端训练在远端 Agent/容器内照常继续；本地重连后自动恢复同步状态、补拉断线期间日志与曲线（R6 锁保持，不重复起新任务）。 |
| **训练 OOM 且白名单自愈耗尽** | 绝不无限重启或空操作批准；保留 checkpoint 与错误证据，弹窗/卡片提供具体可选项（降精度、切 QLoRA、缩短上下文、换更小模型或切云卡）。 |
| **本机/远端未安装任何容器引擎（Docker/Podman）** | 体检页给出清晰安装引导（有容器引擎时仍推荐容器模式）；依已拍板的 `AGENTS.md §2.6 R11` 修订策略（`§8.3 #8`），允许无嵌套 Docker 的云卡容器实例及未装容器的个人电脑使用平台托管隔离 venv 执行正式训练，Apple Silicon 放开大内存本地 LoRA（仍禁 QLoRA），并在 UI 显式标明运行模式。 |

---

## 10 依赖与 R4 审批清单

> 以下新增依赖或外部工具在进入对应里程碑的技术设计前，**必须按 `AGENTS.md §2.6 R4` 与 §3.2 走 ADR + 明确审批**，并同步更新 `uv.lock` / `web/pnpm-lock.yaml` 或镜像定义；本文档本身（含 `2026-12-29 战略修订`）不引入任何新依赖。
> **`2026-12-29 战略修订`移除留痕**：明确**移除**原 `AGENTS.md` 规划中的 `MLflow`（61 个依赖且 3.x File Store 废弃），不引入控制面；实验追踪保持内置 `exp-NNN` 真源，按需由生成工程可选透传 `swanlab` / `trackio`。

| 里程碑 | 预计新增依赖 / 外部服务 | 用途 | 备注 |
| --- | --- | --- | --- |
| **M1** | `openpyxl`（或同类轻量 `.xlsx` 流式解析库） | Excel `.xlsx` 数据上传与预览 | 需固定版本入 `uv.lock`；评估只读流式模式防 zip bomb |
| **M1** | 前端图标库（如 `lucide-react`）与/或轻量字体本地包 | 替代纯文本符号、移除 Google Fonts 外链 | 评估体积与零外链离线加载 |
| **M1** | `llama.cpp` 转换工具（**固定版本 + SHA-256 校验**官方预编译二进制） | GGUF 量化导出 | 用户首次导出确认后按需下载至平台缓存（`§8.3 #11`，兼容 ADR-0023） |
| **M1** | `bitsandbytes`（Linux 平台条件标记）及 GPU 镜像补齐依赖（`flash-attn` / `liger-kernel`） | QLoRA 4-bit 评测/试聊与 GPU 镜像一致化 | 需同步放宽 `core/verify.py` G4 支持 PEP 508 平台标记（`§8.3 #10`） |
| **M1** | 可选轻量前端 E2E 工具（如 Playwright） | 核心小白旅程回归验证 | 仅 dev 依赖，不进运行时包 |
| **M2** | `huggingface_hub`（或受控 HTTP 协议客户端） | HF 模型/数据集检索与带进度下载 | 需评估与现有 `httpx` 直调方案的取舍 |
| **M2** | 公开数据集平台 API（除魔搭/HF 外的目标平台） | 扩展公开数据集检索与导入 | 已归档：见 §13 `OQ-03` 归档与 `ADR-0030`（首批仅 ModelScope/HF，预留 `DatasetHubAdapter` Protocol） |
| **M3** | `keyring`（及可选 SSH 密码/库支持，如 `paramiko` 或 `sshpass` 替代评估） | 安全存储与一次性注入云卡 SSH 公钥 | 绝不写明文配置；需安全评审 |
| **M3** | Docker 引擎与探测驱动的动态 CUDA/镜像或隔离 venv 适配 | 兼容云卡预装 Docker 及无嵌套 Docker 容器云实例 | 不固定单一 CUDA 基线（`§8.3 #9`），严守 R3 结构化决策 |
| **阶段 0 / M3-C** | `swanlab` / `trackio`（可选） | 训练指标外部看板透传 | **仅生成工程可选依赖**，零控制面依赖，不替换 `exp-NNN` 真源 |
| **M4-A** | 跨平台文件锁（优先标准库 `msvcrt`+`fcntl`/`LockFileEx` 封装） | 替换 POSIX `fcntl.flock` 与共享锁 | 优先评估标准库方案（`AGENTS.md §5.1`） |
| **M4-A** | `docling` / 可选 `mineru`（Basic 包 ~400 MB） | 非结构化文档（PDF/DOCX/MD）→ 数据集解析 | **评估可选 extra 或独立隔离解析进程**（防膨胀控制面 6 运行依赖，待 ADR 确认） |
| **M4-B（按需）** | Rust / Tauri 2 工具链、`python-build-standalone`、`uv` | Windows/macOS/Linux 双击桌面安装包 | 严禁 PyInstaller `--onefile`；走 SignPath 免费签名（见 `OQ-05` 归档） |
| **M5** | `unsloth` / `trl`、多模态依赖（如 `pillow` / VLM 处理器） | CUDA 加速后端、DAPO/GRPO、QAT/NVFP4 与多模态微调 | **仅限 CUDA 训练环境/镜像**，严禁装入控制面 venv |
| **M5** | `mlx-lm` / `mlx-vlm` | Apple Silicon 原生训练后端（取代 PyTorch MPS） | **仅限 macOS 训练环境**，严禁装入控制面 venv |

---

## 11 参考（开工前检索记录）

本次需求梳理于 2026-12-26 通过 5 路只读研究子代理完整检索并核对了仓库以下文件：

- **规范与基线文档**：`AGENTS.md`、`README.md`、`docs/spec/prd-v0.2.md`、`docs/spec/modules/README.md` 及 `00-platform.md` ~ `11-chat.md`、`docs/design/architecture.md`、`docs/design/agent-workflow/00-overview.md` ~ `10-plan-m1.md`、`docs/design-system/ftflow-console/MASTER.md`、`docs/guide/full-acceptance-matrix.md`、`examples/tutorial/README.md`。
- **架构决策记录**：`docs/adr/0001-monolith-subprocess.md` ~ `docs/adr/0023-model-weight-export-and-env-doctor.md`。
- **核心领域、模板与容器**：`pyproject.toml`、`scripts/fitness_check.sh`、`src/ftflow/core/` 全部文件、`templates/project/` 全部模板、`docker/ftflow-runtime.Dockerfile`、`docker/ftflow-train.Dockerfile`、`docker/ftflow-train-gpu.Dockerfile`。
- **Agent 与 CLI**：`src/ftflow/agent/` 全部文件、`src/ftflow/cli/main.py`。
- **执行面与远端部署**：`src/ftflow/supervisor/`、`src/ftflow/runtime/`、`src/ftflow/adapters/`、`src/ftflow/deploy/` 全部文件。
- **API 与 Web 前端**：`src/ftflow/api/` 全部文件、`web/package.json`、`web/index.html`、`web/vite.config.ts`、`web/src/` 全部源码。

---

## 12 分期路线图（M1~M5）与 GWT 验收矩阵

### 12.1 里程碑总览

| 里程碑 | 阶段主题 | 涵盖需求 ID | 前置依赖 | 出口判据 |
| --- | --- | --- | --- | --- |
| **M1** | 小白 SFT 闭环 & 真 Bug 清零 | `REQ-ONB-001~005`、`REQ-FIX-001~007`、`REQ-DATA-201~204`、`REQ-SEL-101~102`、`REQ-RUN-101~104`、`REQ-EVAL-101~102`、`REQ-EXP-101~103` | 本 PRD 评审定稿 + M1 ADR | 单测/ruff/mypy/前端构建/`fitness_check.sh` 全绿；干净本地环境浏览器零 CLI 跑通示例与 `.xlsx` 全流程 + Linux 4-bit 评测/试聊 + 确认后按需下载校验 `llama.cpp` 导出 Ollama/GGUF/Merged；开发者模式导出通过 G1–G6。 |
| **M2** | 「只有一句想法」造数据 & 三方生态 | `REQ-ECO-001~005` | M1 闭环稳定 + M2 ADR | Web 无本地数据经 AI 合成与数据集搜索两条路均可跑通训练验证导出；ModelScope/HF 双源带进度拉取；对话助手与工作台双向打通且 LLM 确认/路由回归测试全绿。 |
| **M3**（M3-A/B） | 自租云卡小白向导 & 动态运行适配 | `REQ-CLOUD-001~003` | M1 + M2 完成 + 真实云卡测试机 | 代码已落地（ADR-0032/0033）；待阶段 0 在真实 AutoDL/Runpod 完成 `cu118/121/124`、Docker `--gpus`、`managed_venv` 与增量遥测端到端验收。 |
| **阶段 0 / M3-C**（`2026-12-29 战略修订`） | M3-C 收口 + 静默翻车防呆 + Coding Agent 零依赖破圈 | `REQ-CLOUD-004`、`REQ-EVAL-103` + 战略修订新增护栏 | M3-A/B 代码基线 + AutoDL/Runpod 真机 | 远端导出回传与清理确认、远端 GPU Playground SSH 隧道代理通过真机验收；`remote_agent.py` 远端自动关机/大盘缓存重定向/`HF_HUB_DISABLE_XET=1` 生效；模板与全零 `<tool_call>` 静态安检、FP16 反量化合并验真、`llama.cpp` SHA-256、双向换序 Judge 落地；`skills/ftflow/SKILL.md` + `ftflow --json`（≤4 KB）、SwanLab/Trackio 透传、ROI 估算卡上线。 |
| **M4-A（瘦身先行）**（`2026-12-29 战略修订`） | 跨平台内核 + 轻量托盘分发 + 云卡 FinOps + 文档造数 | `REQ-XPLAT-001`、`REQ-XPLAT-003` + FinOps / 文档造数 ADR | 阶段 0/M3-C 收口 + M4-A ADR | 7 类 POSIX 阻塞清零且三端 CI 绿；Python 系统托盘/浏览器 `--app` + WinGet/Homebrew Cask/`uvx` 分发就绪；Runpod REST v2 `stopAt`/AutoDL `autodl.art`/Vast.ai 薄适配打通；`Docling`/可选 `MinerU 4.5` 文档→数据集章节级防泄漏管线冒烟通过。 |
| **M5（主力前移）**（`2026-12-29 战略修订`） | 多引擎跃迁：`unsloth_trl` + `mlx` + RFT + Tool-Calling + VLM | `REQ-ADV-001~003`（升级扩展） | M4-A 稳定 + 各子项独立 ADR | `core/ports.py` 多后端路由与 Spec 多阶段打通；`unsloth_trl`（DAPO/FP16/FP8 RL/NVFP4/QAT）与 `mlx`（替代 MPS）契约与冒烟全绿；Grader DSL RFT、Tool-Calling 一等模板（含 Thinking Leakage 检测）、VLM 图文闭环 + `mmproj` 双文件导出 + imatrix 量化与导出后自动复测门禁通过。 |
| **v2.0（含按需 M4-B）**（`2026-12-29 战略修订`） | Safe-AutoResearch + Trace 飞轮 + 精简 `/mcp` + Distill 2.0 + Tauri 2 | 新增需求另立 PRD/ADR + `REQ-XPLAT-002`（M4-B） | M5 稳定 + 开源合规/SignPath 就绪（M4-B） | Safe-AutoResearch 预算墙循环与基座换代回归套件可用；可选精简 `/mcp`（≤8–10 工具，L3 必走 R4）与外部 Trace 导入器上线；OPD/SDFT 冒烟通过；M4-B Tauri 2 + `python-build-standalone` + `uv` + SignPath 安装包三端实测零黑框（严禁 PyInstaller `--onefile`）。 |

### 12.2 核心 GWT 验收矩阵

| REQ-ID | 里程碑 | 验收判据（Given / When / Then） | 验证命令 / 可观察证据 |
| --- | --- | --- | --- |
| `REQ-ONB-001` | M1 | **Given** 空工作区首次打开 Web **When** 查看首页 **Then** 显示「我有数据」「我只有想法」与「一键试用示例数据」入口，进入项目后步骤顺序为数据→选型→训练→评测→导出 | 浏览器 E2E 截图与操作记录 |
| `REQ-ONB-002` | M1 | **Given** 断网/屏蔽外部字体域名打开 Web **When** 切换亮/暗主题与简洁/开发者模式 **Then** 首屏 `< 2s` 正常渲染无外链阻塞；简洁模式隐藏 CLI/代码/drift 等面板，开发者模式全部恢复可见 | 网络面板零外部字体请求 + 双模式切换记录 |
| `REQ-ONB-003` | M1 | **Given** 未设任何环境变量启动 `ftflow web` **When** 在设置中心填写 LLM Key 与模型镜像并保存 **Then** 立即生效无需重启；`git diff`、日志与 `project.yaml` 均搜不到明文密钥 | API 契约测试 + `git grep` 凭据检查 |
| `REQ-ONB-004` | M1 | **Given** 工作区缺少缓存目录且无在跑任务 **When** 在 Web 体检页点击修复并确认 **Then** 修复项变为通过；若存在 running 任务则拒绝修复并提示原因（R1/R7） | API 单测（退出码 17/6）+ 页面状态截图 |
| `REQ-ONB-005` | M1 | **Given** 存在一个闲置项目与一个训练中项目 **When** 分别触发重命名、复制与删除 **Then** 闲置项目可重命名显示名/复制/经确认删除并释放磁盘；训练中项目禁止删除 | `pytest` 项目生命周期测试 + 磁盘前后对比 |
| `REQ-FIX-001` | M1 | **Given** 12G 显卡完成 7B QLoRA 训练，且工程含 Linux 条件标记 `bitsandbytes` **When** 执行 `verify --standalone`、`eval` 与 `serve` **Then** G4 校验放行带平台标记的锁版本依赖，`eval`/`serve` 按 `bf16`/`fp16`/4-bit 加载成功返回指标与回答，不再因 fp32 OOM | `pytest` verify 单测 + GPU 实测日志与 `reports/evaluation.json` |
| `REQ-FIX-002` | M1 | **Given** 模型已通过 `ftflow pull` 下载至 `<workspace>/cache` **When** 断网运行独立 `eval.py` 或 `serve/app.py` **Then** 直接命中本地快照完成加载，零联网请求 | 离线环境运行退出码 0 日志 |
| `REQ-FIX-003` | M1 | **Given** macOS/MPS 环境新建项目并应用推荐 **When** 读取 `project.yaml` **Then** 未强写 `qlora`，且 `model.id`、`scheduler`、`warmup_ratio` 均已按推荐值落盘 | `pytest` generator/API 测试 |
| `REQ-FIX-004` | M1 | **Given** 中文长问答/CoT 样本（> 2048 字符） **When** 生成画像与构建数据 **Then** 中文 token 估算误差显著优于 `chars/4`，且样本不被默认硬阈值静默丢弃 | `pytest` profile/build_data 单测 |
| `REQ-FIX-005` | M1 | **Given** 容器模式训练运行中 **When** 执行 `stop` **Then** `podman ps`（或 M3 `docker ps`）无该任务残留容器；启动时容器内可读取挂载的模型缓存目录 | 容器冒烟日志 + `ps` 输出为空 |
| `REQ-FIX-006` | M1 | **Given** OOM 出现在日志倒数第 25 行，或白名单已耗尽 **When** 触发恢复流程 **Then** 仍准确识别 OOM；白名单耗尽时审批卡片附真实可选方案且批准后确实改写配置 | `pytest` recovery 单测 |
| `REQ-FIX-007` | M1 | **Given** 首次对话即返回 `failed`、推荐含备选与 diff **When** 查看 UI **Then** 报错可见、提示与 diff 使用中性/成功样式而非 `.errors` 红色、doctor 与 models 共享同一缓存目录名 | 前端组件/E2E 验证 + `doctor` 单测 |
| `REQ-DATA-201` | M1 | **Given** 一份多列 `.xlsx` 客服表 **When** 拖入上传向导完成列映射并确认 **Then** 预览前 20 行正确、成功生成 `raw.jsonl` 与快照 | `pytest` importer 测试 + 浏览器验证 |
| `REQ-DATA-202` | M1 | **Given** 已导入含重复/短/坏行的数据 **When** 打开数据工作台 **Then** 页面渲染 `profile.json` 各项统计与坏行计数 | 前端页面验证 |
| `REQ-DATA-203` | M1 | **Given** 审计发现 3 处 train/test 重叠 **When** 在网页编辑/删除冲突行或点一键去重 **Then** 自动保留旧快照，重跑 R2 审计输出 0 条重叠并允许继续 | `reports/leakage.json` + 快照目录检查 |
| `REQ-DATA-204` | M1 | **Given** 上传 2 条样本 **When** 提交导入/构建 **Then** UI 提前提示样本过少与推荐最小条数，不直接抛出晦涩退出码 11 | 前端提示截图 + 单测 |
| `REQ-SEL-101` | M1 | **Given** 打开模型选择界面（含 24GB 统一内存 Apple Silicon） **When** 浏览目录与推荐 **Then** 覆盖至少 Qwen/DeepSeek/Llama/Gemma/GLM 系列并标注显存/体积/中文能力/缓存状态、支持手填任意 ID，且 MPS 不再被硬锁 `≤1B` 仍禁选 QLoRA | 目录配置 + `pytest` selector 单测 |
| `REQ-SEL-102` | M1 | **Given** 用户在推荐页选择备选模型或调整「速度/平衡/效果」档位及轮数 **When** 点击保存应用 **Then** `project.yaml` 与 recipe 同步更新且 `validate` 退出码 0 | API 测试 + `project.yaml` diff |
| `REQ-RUN-101` | M1 | **Given** 用户启动一键串联流水线 **When** 刷新或关闭重开浏览器 **Then** 服务端仍按步骤推进并可在重开后查看实时阶段与恢复 | API/重启恢复测试 |
| `REQ-RUN-102` | M1 | **Given** 训练正在运行 **When** 打开任务监控 **Then** 展示中文状态、进度条、ETA、自动刷新的 Loss/显存曲线及基于 `rules.py` 的健康解读文字 | 浏览器监控页实测记录 |
| `REQ-RUN-103` | M1 | **Given** 训练触发越界自愈审批 **When** 用户在 Web 选择恢复方案并批准 **Then** 调用 `heal/decision` 执行变更并记入审计，无静默改参 | API 契约测试 + 审计日志 |
| `REQ-RUN-104` | M1 | **Given** 任务失败 **When** 查看报错提示 **Then** 页面当前视口可见白话错误与「直达日志」按钮；日志支持过滤、高亮、暂停滚动与下载 | 前端交互验证 |
| `REQ-EVAL-101` | M1 | **Given** 已完成训练 **When** 运行评测 **Then** 报告给出指标优劣方向与白话总结、生成不再截断于 48 token，并支持可选 LLM Judge 打分 | `reports/evaluation.json` + Web 报告截图 |
| `REQ-EVAL-102` | M1 | **Given** 已有至少 2 个 `exp-NNN` adapter **When** 进入在线试聊 **Then** 可切换版本、进行多轮流式同屏基座/微调对比、并从测试集一键抽题 | 浏览器流式对比记录 |
| `REQ-EXP-101` | M1 | **Given** 训练产物 `exp-001` **When** 在 Web 导出页选择 Merged / GGUF / Ollama **Then** 后台执行产出目标文件或注册至 Ollama、展示可复制接入命令，且目标目录被 `git check-ignore` 拦截 | `pytest` export API 测试 + 实测产物清单 |
| `REQ-EXP-102` | M1 | **Given** 基础模型为 Llama-3/Gemma 且本地缺 `llama.cpp` **When** 用户确认导出 GGUF/Ollama **Then** Modelfile 自动匹配其对话模板，且仅在确认后下载固定版本 + SHA-256 校验通过的预编译 `llama.cpp` 二进制（哈希不符则拒绝执行） | 单测断言 TEMPLATE 与 SHA-256 校验失败分支 |
| `REQ-EXP-103` | M1 | **Given** 切换开发者模式 **When** 导出独立工程 **Then** 运行 `ftflow verify <name> --standalone` 退出码 0（G1–G6 全过） | CLI 输出与退出码 0 |
| `REQ-ECO-001` | M2 | **Given** 无本地数据、已配教师 Key **When** 在 Web 完成目标/条数/预算设置并批准合成 **Then** 预算正确区分 USD/CNY 且计入 Judge 成本，样本可预览删改并打包入训；无思考链教师不因默认设置被丢空 | `pytest` distill 单测 + Web 实测 |
| `REQ-ECO-002` | M2 | **Given** 选择 HF 或 ModelScope 模型 **When** 触发拉取 **Then** Web 实时更新下载进度百分比、速率与 ETA，结束后自动标为「已缓存」 | 下载事件流测试 + 实测截图 |
| `REQ-ECO-003` | M2 | **Given** 在数据集搜索页输入关键词 **When** 过滤许可证、预览前 20 行并点一键导入 **Then** `LICENSE_DENY` 候选被拦截，选定集自动转换进入 `datasets/source/` | API 测试 + `reports/collect.json` |
| `REQ-ECO-004` | M2 | **Given** 在对话助手输入目标（无 `data_path`） **When** 走完推荐/远端选择/确认（含 LLM 模式）/训后请求评测与导出 **Then** 不硬编码 `qlora`/`local`、LLM 确认无死循环、训后不再因 `DONE` 锁死拒绝评测/导出指令 | `pytest` planner 单测 + `chat` 端到端记录 |
| `REQ-ECO-005` | M2 | **Given** 对话生成了一个项目和任务 **When** 点击消息内深链或上传卡片 **Then** 无缝跳转对应工作台/试聊/导出页或完成数据上传 | 浏览器端到端验证 |
| `REQ-CLOUD-001` | M3 | **Given** 一段 `ssh -p 31234 root@connect.example.com` 命令 **When** 粘贴入「算力与云卡」向导并配密码或密钥测试 **Then** 自动拆解字段、首次强制人工确认指纹（变动退 18）、显示 GPU/显存/磁盘卡片 | API 单测 + 真实云卡接入记录 |
| `REQ-CLOUD-002` | M3 | **Given** 两类云卡（仅装 Docker 宿主机；无嵌套 Docker 的容器云实例） **When** 执行环境探测与发起训练 **Then** Agent 与选型器动态产出结构化执行计划并分别经匹配 CUDA 镜像的 Docker 或平台托管隔离 venv 成功跑通 QLoRA（不硬编码单一 CUDA） | `pytest` 探测决策单测 + 真实云卡训练日志（`cuda:0`） |
| `REQ-CLOUD-003` | M3 | **Given** 远端 detached 训练运行中 **When** 在本地打开监控页 **Then** 日志尾与 Loss/显存曲线持续更新而非停留在初始状态；Agent 漂移时可一键升级 | 远端运行期实时截图与记录 |
| `REQ-CLOUD-004` | M3 | **Given** 远端训练完成 **When** 请求导出 GGUF/Merged 并下载 **Then** 在云端执行转换后仅传输目标产物，SHA-256 校验通过 | 回传 manifest 与本地哈希比对 |
| `REQ-EVAL-103` | M3 | **Given** 本机无 GPU、模型训在远端云卡 **When** 在本地 Web 打开在线试聊 **Then** 自动在远端 GPU 起服并代理流式对话，空闲超时自动回收释放显存 | 远端试聊记录 + 显存释放验证 |
| `REQ-XPLAT-001` | M4 | **Given** Windows/macOS/Linux 测试矩阵 **When** 跑锁竞争、后台起停与独立工程启动脚本 **Then** 三端均通过且 G1–G6 不破损 | 三端 CI 测试退出码 0 |
| `REQ-XPLAT-002` | M4 | **Given** 干净桌面系统 **When** 安装并双击启动安装包后关闭窗口 **Then** 无黑框终端直达主界面；若后台有训练任务则提示确认且不强杀（R1） | 三端安装包实测录屏/日志 |
| `REQ-XPLAT-003` | M4 | **Given** 首次启动桌面端选择「只用云卡」 **When** 完成引导 **Then** 本地不下载任何 PyTorch/CUDA；切到「本机训练」可一键安装隔离环境 | 安装前后目录体积对比 |
| `REQ-ADV-001` | M5 | **Given** 启用 Unsloth Adapter **When** 运行 `scripts/fitness_check.sh` 与契约测试 **Then** `core/` 零引擎字面量泄露，契约测试全绿 | `fitness_check.sh` + `pytest` |
| `REQ-ADV-002` | M5 | **Given** 上传偏好对数据（chosen/rejected）或奖励任务 **When** 执行 DPO/GRPO **Then** Spec 校验通过并完成端到端小模型冒烟 | 冒烟日志与报告 |
| `REQ-ADV-003` | M5 | **Given** 上传图文对样本 **When** 运行 VLM 训练并在试聊中上传测试图 **Then** 可完成基座 vs 微调图文对比回答 | 冒烟日志与对比截图 |

---

## 13 开放问题

> **已拍板归档**：`OQ-01`（`llama.cpp` 按需确认下载 + SHA-256 校验）、`OQ-08`（修订 R11 放开无嵌套 Docker 云卡/本机隔离 venv 与 Apple Silicon 本地 LoRA）、`OQ-09`（探测环境后由 Agent 动态决策 CUDA 与运行模式）、`OQ-10`（M1 一步到位支持 Linux `bitsandbytes` 平台标记与 GPU 镜像补包）均已由用户于 2026-12-26 拍板，见 `§8.3 #8–#11`；`OQ-02`（Excel 多 Sheet 默认首个非空 Sheet + Sheet 下拉选择，见 `ADR-0026`）已随 M1-C 落地归档；`OQ-03`（2026-12-27 用户拍板 A1：M2-B 首批仅接入 ModelScope 与 HuggingFace，抽象可扩展 `DatasetHubAdapter` Protocol 预留 OpenDataLab/Kaggle 插件位且不伪造数据，见 `ADR-0030`）已归档；**2026-12-29 战略修订归档**：`OQ-04`（Windows 训练路径定稿：**云卡优先 0 MB 下载 → WSL2 推荐 → 原生 Windows CUDA 实验性**，禁 DeepSpeed/FA2）、`OQ-05`（桌面分发与签名定稿：**M4-A 托盘/浏览器 `--app`/WinGet/`uvx` 避签名门槛；M4-B 合规就绪后走 SignPath Foundation 免费代码签名**，因 Artifact Signing 仅限美加且微软 2024 起取消 EV 即时 SmartScreen 信誉）、`OQ-06`（M5 VLM 首批重点适配模型族定稿：**`Qwen3.5-4B/9B`、`Qwen3-VL`、`Gemma 4 E4B`、`PaddleOCR-VL-0.9B`**）。下方保留历史跟踪项与已关闭对照。

| ID | 问题 | 影响范围 | 负责人 | 截止时机 |
| --- | --- | --- | --- | --- |
| ~~**OQ-04**~~ | ~~Windows 本地训练支持范围~~ → 已归档（2026-12-29）：云卡优先（0 MB）→ WSL2 推荐 → 原生 Windows CUDA 实验性 | `REQ-XPLAT-001`、`REQ-XPLAT-003` | rs | 已归档 |
| ~~**OQ-05**~~ | ~~M4 桌面安装包签名与公证策略~~ → 已归档（2026-12-29）：M4-A 托盘/WinGet/`uvx` 避签名，M4-B 走 SignPath 免费签名 | `REQ-XPLAT-002` | rs | 已归档 |
| ~~**OQ-06**~~ | ~~M5 VLM 首批重点适配模型族~~ → 已归档（2026-12-29）：`Qwen3.5-4B/9B`、`Qwen3-VL`、`Gemma 4 E4B`、`PaddleOCR-VL-0.9B` | `REQ-ADV-003` | rs | 已归档 |
| **OQ-07** | 既有 `AGENTS.md §1.1` 与 `docs/design/architecture.md`、`docs/spec/prd-v0.2.md` 中的部分陈旧口径（如测试数、GUI 版本表述、`ftflow web` help 文案仍写「只读 API」）是否安排在 M1 首个清理 PR 中同步更新？ | 文档一致性 | rs | M1 开工时 |
