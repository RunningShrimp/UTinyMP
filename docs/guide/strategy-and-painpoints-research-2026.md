# 2026 战略方向、社区痛点与路线图演进调研

> 调研基准日期：2026-12-29。代码审计基线：`HEAD a3dc402`（`refactor/audit-remediation-wave5` 已合入）。由 5 个并行只读代理分头检索与核验（竞品格局、社区与业界真实痛点、2025–2026 后训练技术范式迁移、AI-Native 控制面与打包生态、本仓代码现状与缺口审计），本文为综合定稿。
>
> 姊妹篇：[finetune-research.md](finetune-research.md)（第一轮：微调流程与算法总览） · [efficient-training-research.md](efficient-training-research.md)（第二轮：效率优化前沿）。
>
> 服务对象：`ftflow`（`UTinyMP` / `model_train_framework`）——单人 + AI 审查维护（`AGENTS.md` 模块 D），恪守 R1–R12 安全红线与 G1–G6 独立工程导出契约。
>
> 事实分级口径（对齐 `AGENTS.md §0.3`）：**`[实测]`**（本仓代码/命令验证） / **`[官方]`**（官方仓库、Release、文档、API 核验） / **`[论文]`**（arXiv 原文） / **`[实证]`**（社区一手 GitHub Issue、HN 讨论、工程复盘） / **`[推断]`**（基于事实的战略研判与工程推演） / **`[已拍板]`**（2026-12-29 用户确认决策）。逐份引用清单见 §11。

## 目录

1. [核心结论与已拍板战略共识](#1-核心结论与已拍板战略共识)
2. [社区与业界真实痛点图谱（2025–2026 实证）](#2-社区与业界真实痛点图谱20252026-实证)
3. [2025–2026 竞品全景对比与护城河重定位](#3-20252026-竞品全景对比与护城河重定位)
4. [2025–2026 后训练技术范式迁移（增量更新）](#4-20252026-后训练技术范式迁移增量更新)
5. [AI-Native 控制面、云卡 FinOps、跨平台打包与实验追踪](#5-ai-native-控制面云卡-finops跨平台打包与实验追踪)
6. [本仓代码现状与能力缺口审计（`HEAD a3dc402` 实测）](#6-本仓代码现状与能力缺口审计head-a3dc402-实测)
7. [修订后的四阶段发展路线图（已拍板）](#7-修订后的四阶段发展路线图已拍板)
8. [明确不做清单（Do Not Chase）](#8-明确不做清单do-not-chase)
9. [风险与开放问题](#9-风险与开放问题)
10. [`AGENTS.md` 与 `docs/spec/prd-v1.0.md` 定向修订草案](#10-agentsmd-与-docsspecprd-v10md-定向修订草案)
11. [参考来源清单](#11-参考来源清单)

---

## 1. 核心结论与已拍板战略共识

### 1.1 2025–2026 微调赛道三大结构性洗牌

1. **本地小白桌面微调进入全栈红海** `[官方]`：**Unsloth**（85,649★，已反超 LLaMA-Factory 的 76,741★）在 2026 年推出原生 **Unsloth Desktop / Studio**（Windows / macOS / Linux），整合 MLX、Dynamic 3.5 GGUF、NVIDIA NeMo Data Designer 文档合成数据配方与本地聊天/MCP；中文生态中，阿里 ModelScope 的 **ms-swift 5.0**（2026-12-09 发布，16,385★）推出 **TrainBench WebUI + AutoResearch + `--mode remote`** 与国产算力 Day-0 支持。
2. **「Coding Agent + Skills/MCP + 弹性算力」成为新默认入口** `[官方]`：Hugging Face **AutoTrain** 与 PyTorch **`torchtune` / `torchforge`** 已停止或暂停维护；**`huggingface/skills`**（11,584★）+ HF Jobs、Runpod/Vast.ai/Axolotl 官方 Skills 与 Karpathy **`autoresearch`**（103,168★）推动开发者直接在 Claude Code / Cursor / Codex 内编排训练。同时，Agent 自由拼写 shell 脚本引发的数据泄漏、原地覆盖、误杀进程与烧卡失控成为最大工程隐患 `[推断]`。
3. **本仓处于单人维护体量临界点** `[实测]`：`src/ftflow/`（118 文件，67,108 行）+ `web/src/`（85 文件，45,207 行，另含 6,795 行 `api.generated.ts`）+ `tests/`（101 文件，59,602 行）+ `templates/`（15 文件，2,489 行）合计约 **17.4 万行**，由单人 + AI 审查维护（`AGENTS.md` 模块 D）。策略上不能在「厚重桌面端 + 全算法大而全」方向正面拼人力，而应放大既有安全控制面与独立工程工厂优势 `[推断]`。

### 1.2 用户已拍板的 4 项战略共识（2026-12-29）`[已拍板]`

| 编号 | 决策主题 | 已确认口径 |
| --- | --- | --- |
| **A1** | 产品对外第一差异化主轴 | **双轮驱动**：保留小白轻 Web 引导体验，同时将「**Coding Agent 安全执行内核（`SKILL.md` + 精简 `/mcp`）+ G1–G6 独立工程交付 + 云卡防烧钱管家**」升为第一主轴 |
| **A2** | `PRD v1.0` M4 与 M5 优先级调整 | **M4 瘦身先行**：先交付 **M4-A**（跨平台内核 + 系统托盘 / 浏览器 `--app` + WinGet / `uvx` + WSL2 优先），将 Rust/Tauri 2 打包延至 **M4-B**，主力前移给 **M5 多引擎** |
| **A3** | 2026 实测纠偏项全量纳入 | ① 将「PDF/DOCX/MD 非结构化文档 → 数据集（Docling/MinerU）」从非目标转入正式路线图；② 移除 `AGENTS.md` 中的「计划：MLflow file store」，改为内置 `exp-NNN` 真源 + 配方可选透传 SwanLab / HF Trackio；③ 纳入 Apple Silicon 原生 MLX Adapter，取代 PyTorch MPS 作为 Mac 首选训练后端；④ 阶段 0 优先补齐「远端 Agent 侧自动关机 + 大盘缓存重定向 + 模板/全零 token 静态安检 + FP16 反量化合并验真」 |
| **A4** | 交付形式 | 完整沉淀本文至 `docs/guide/strategy-and-painpoints-research-2026.md`，并同步给出 `AGENTS.md` 与 `docs/spec/prd-v1.0.md` 的定向修订草案（**本轮不直接改动上述两份规范与业务代码**） |

### 1.3 六处既有文档假设纠偏表

| 既有文档位置 | 原规划 / 假设 | 2026-12 核验现实 | 纠偏结论 `[已拍板]` |
| --- | --- | --- | --- |
| `AGENTS.md §1.1` (L44) / `§5.3 #3` (L231) | 计划引入 **MLflow file store** | MLflow 3.x（`v3.19.0`）已将 File Store 标为 `TO BE DEPRECATED SOON`（默认切 SQLite），且 PyPI 依赖达 **61 个包**（接近本仓 `uv.lock` 35 包的 2 倍） `[官方]` | 放弃引入 MLflow 进控制面；保留内置 `exp-NNN` 真源，训练配方按需透传 **SwanLab**（国内首选）与 **HF Trackio**（国际/Agent 本地 SQLite 首选） |
| `docs/spec/prd-v1.0.md §3` (L80) | 非结构化文档（PDF/Word/MD/TXT）抽取 SFT 暂缓为**非目标** | 社区 P0 级卡点；`Easy-Dataset`（15.2k★）、Unsloth Data Recipes、`Docling v2.159.2`（72.6k★）、`MinerU v4.5.6`（88.6k★，Basic 包 ~400 MB）已将其标配化 `[官方/实证]` | 转入正式路线图，作为「我有文档，帮我造数据」起点，按章节粒度切分防泄漏并衔接现有两阶段合成 |
| `AGENTS.md §1.1` (L52) / `prd-v1.0.md §6.5` (L165) | macOS 仅用 **PyTorch MPS**（禁 QLoRA） | PyTorch MPS 2025–2026 积压 **604 个**内存泄漏/崩溃/算子 Issue；Ollama 与 Unsloth Desktop 已转向 **Apple Silicon MLX**（`mlx-lm` / `mlx-vlm` 原生支持 4-bit QLoRA/GRPO/VLM） `[官方/实证]` | M5 新增 **`mlx` Adapter** 取代 PyTorch MPS 作为 Mac 首选训练后端，释放 24–128 GB 统一内存 |
| `docs/spec/prd-v1.0.md §8.1` (L222–229) | M4 直接上 **Tauri + Python Sidecar** 三端安装包 | Microsoft Artifact Signing 个人开发者认证**仅限美加（不含中国大陆）**；微软自 2024 年起取消 EV 证书即时 SmartScreen 信誉；macOS 15+ 取消右键绕过 Gatekeeper；直接竞品 **Kiln AI** 采用 Python 托盘 + 浏览器方案 `[官方]` | 拆分为 **M4-A**（跨平台内核 + 托盘/浏览器 `--app` + WinGet/`uvx` + WSL2 优先）与 **M4-B**（开源合规就绪后按需 Tauri 2 + SignPath 免费签名） |
| `docs/spec/prd-v1.0.md §12.1` (L326–327) | Unsloth / GRPO / VLM 排在桌面端之后的 **M5（原 M8）** | LLaMA-Factory `v0.9.5`（2026-05-30）后大版本放缓且无原生 GRPO（拆至 EasyR1）、无 MLX、无原生 QAT/FP8 RL；主流需求已转向 Qwen3.5 / GRPO-DAPO / VLM `[官方]` | 前置多引擎解耦，M4 瘦身后主力前移至 M5（`unsloth_trl` + `mlx` + RFT + VLM） |
| `efficient-training-research.md §6.3` (L241) | “NVFP4 仅 Blackwell 有效，无本平台意义” | Unsloth 支持**任意 NVIDIA 卡**通过 Triton ≥3.3 kernel 做 `load_in_4bit="nvfp4"/"mxfp4"` LoRA 训练；且 RTX 5080/5090 Blackwell 已成为 2026 主力消费/云卡 `[官方]` | 硬件探测与导出纳入 Blackwell (`sm_120`)、CUDA 12.8+/13、TorchAO QAT 与 NVFP4 |

---

## 2. 社区与业界真实痛点图谱（2025–2026 实证）

### 2.1 按 `严重度（1–5）× 频次（1–5）` 排序的痛点全景矩阵 `[推断/实证]`

| 排名 | 痛点类别 | 严重度 | 频次 | 综合分 | 典型真实症状与一手实证 | 核心根因 |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **P0-1** | **Chat Template / `<think>` / `<tool_call>` / EOS 错配** | 5 | 5 | **25** | Loss 正常但推理无限复读（`LlamaFactory#8365`, `self-llm#326/#442`）；`Qwen2.5-Coder` `<tool_call>` 输入嵌入全零且默认 LoRA 冻结 `embed_tokens`/`lm_head` 导致永远吐不出工具标签（`peft#4130`, 2026-11）；TRL 迁移 `{% generation %}` 掩码因多数模板缺失静默失效（`trl#5471`）；混合模型纯非思考 SFT 摧毁推理或引发 **Thinking Leakage**（arXiv `2610.14270`）；Qwen3.5 packing 出现 `loss=0`（`axolotl#3453`, `ms-swift#8448`） | 训推模板不一致；特殊 token 未训练；新框架掩码协议变更；混合思考模板边界缺失 |
| **P0-2** | **环境与硬件依赖地狱（CUDA / Blackwell / Windows / MPS）** | 5 | 5 | **25** | `flash-attn` 在 RTX 5090 Windows 编译 6 小时或核崩溃（`flash-attention#1560/#1763`）；`transformers v5` 融合 MoE 权重导致 `bitsandbytes` 失败（`bitsandbytes#1849`）；`unsloth` 2025–2026 积压 **241 个** Win/WSL/Triton Issue；`pytorch` 积压 **604 个** MPS 内存泄漏/崩溃 Issue（`#154329/#178079`） | PyTorch/CUDA/Triton/`transformers v5`/vLLM 网状耦合；Windows 原生与 MPS 缺乏一等维护 |
| **P0-3** | **导出、合并与量化「最后一公里」质量断崖** | 5 | 4.5 | **22.5** | **4-bit QLoRA 直接 merge 必损质量**（`peft#2321` 与 `mlx-lm#654` 官方确认，俄语 CoT 直接退回英语，需先 `--dequantize` 到 FP16/BF16）；框架 merge bug 静默退回原基座（`unsloth#2009`, `ms-swift#3974/#5450`）；合并丢词表（`LlamaFactory#10169`）；VLM 转 GGUF 丢视觉（`unsloth#2290`）；均匀 `Q4_K_M` 压碎 MoE/推理模型；Ollama 自研 ggml 引擎引入回归（HN 648 pts *Friends Don't Let Friends Use Ollama*） | 低精度直合并舍入误差；量化策略模型无关；推理引擎模板与结构化输出回归 |
| **P0-4** | **非结构化业务数据 → 高质量微调集转化与清洗断层** | 5 | 4.5 | **22.5** | 手里只有 PDF/Word/工单/代码库，无从切成干净 SFT/偏好对；纯文本硬切污染表格；合成数据脱离真实脏噪声（“nice noise dust”, `HN:44206198`）；先扩增后随机切分导致隐性 Train/Eval 泄漏；长样本加载爆 RAM（`axolotl#2975`） | 数据工具与训练框架割裂；缺 OCR/版面解析、去重、污染审计与失败驱动合成 |
| **P0-5** | **「Loss 降了模型变差了」与评测瘫痪** | 4.5 | 4.5 | **20.25** | 过拟合/灾难性遗忘、工具调用断裂（`LlamaFactory#8219`, `llama.cpp#20837`）；MMLU 脱离业务且本地复现差 30%（`evalscope#1302`）；LLM-as-a-Judge 存在自偏好/位置/长度偏见（arXiv `2410.21819`）与高成本 | 缺通用重放与早停；无 Base vs SFT 业务回归测试套件 |
| **P1-6** | **自租云 GPU 运维噩梦（AutoDL / Runpod / Vast.ai）** | 4 | 5 | **20** | **AutoDL 30 GB 系统盘被 `/root/.cache` 秒爆**（`qa1`）；连 `HF_DATASETS_CACHE` 都可能被忽略（`datasets#7480`）；SSH 断连杀任务、僵尸进程占显存；**忘关机整晚扣费**（AutoDL 官方明示 `start_command` 退出不自动关机；AWS 曾现 $69k 账单 `HN:46055734`）；HF Xet 协议下载卡 99%（需 `HF_HUB_DISABLE_XET=1`）；Vast.ai 矿机限频与安全逃逸（`HN:50427900/#50676292`）；Spot 抢占续训失败 | 计费、缓存、进程托管全靠人工；缺乏远端侧自动关机与断点续训编排 |
| **P1-7** | **「到底该不该微调？」与 ROI 误判** | 4.5 | 4 | **18** | 花 2 周微调动态知识库 QA，效果不如 1 天调好的长上下文 Prompt + RAG（HN 416 pts `HN:47246296`） | 将微调误用于注入频繁变动事实知识，缺乏低成本基线验证 |
| **P1-8** | **基座高速换代（Base Model Churn）与血缘失控** | 4 | 4 | **16** | Qwen2.5→3→3.5→3.6→3.8→4、Gemma2→3→4、Llama3→4 半年一代，旧 LoRA 作废且模板/挂载模块全变；框架小升级导致同代码结果突变（`unsloth#2933`, `LlamaFactory#8600`） | 缺不可变数据版本 + 配方锁定 + 换基座一键重跑流水线 |
| **P2-9** | **多 LoRA 动态服务化与推理一致性** | 3.5 | 3.5 | **12.25** | `vllm` 积压 379 个 LoRA Issue、`sglang` 积压 137 个 LoRA Issue；同一权重换引擎或开受限解码导致工具调用准确率崩盘（Ubicloud 2026-10, HN 172 pts） | 推理引擎对新 MoE/VLM LoRA 与语法约束支持滞后 |

### 2.2 双维对比：用户层级 × 区域生态

| 维度 | 小白 / 个人 / SMB | 资深 ML 工程师 / 企业团队 |
| --- | --- | --- |
| **决策盲区** | 盲信微调能“背下公司 PDF”，缺 RAG/Prompt 基线 | 能识别蒸馏/工具调用场景，但面临 ROI 算账与基座换代维护债 |
| **数据卡点** | 不懂 JSONL/ShareGPT，PDF/Excel/工单无从下手；误把 PAD 当 EOS | 合成数据分布偏移、多轮 `<think>`/tool 掩码精度、隐性泄漏与 PII 脱敏 |
| **环境与云卡** | Windows 装不上 `flash-attn`/`bitsandbytes`/Triton；Mac MPS 爆内存；AutoDL 爆盘/断连/忘关机 | RTX 5090 + `transformers v5`/DeepSpeed 冲突；多卡 NCCL 超时；Spot 抢占续训失败 |
| **评测与部署** | 手聊 5 句就验收；导进 Ollama 变傻不知根因 | 通用榜失真、Judge 偏见、多 LoRA 动态服务化与量化帕累托调优 |

| 维度 | 中国本土生态特有痛点 | 全球海外生态痛点 |
| --- | --- | --- |
| **云算力平台** | AutoDL 30 GB 系统盘陷阱、无卡模式重启常缺原宿主机卡、手拼 `&& /usr/bin/shutdown` 丢日志、扩容本地数据盘关机仍计费且无冗余 | Runpod/Vast.ai/AWS 忘关机账单焦虑、Vast.ai 个人矿机限频与安全漏洞、Spot 抢占 |
| **网络与分发** | `source /etc/network_turbo` 不稳且干扰流量、`hf-mirror` 与 ModelScope 偶发不同步、网盘限速 | HF Xet 下载协议频繁卡死 90%–99% 及 429 限流、Ollama pull 进度回滚 |
| **基座与硬件** | 强聚焦 Qwen/DeepSeek/GLM/InternVL/MiniCPM、LLaMA-Factory/ms-swift、中文 `<think>`、昇腾 910B 等国产卡 | Llama/Gemma/Qwen/`gpt-oss`/Mistral、Unsloth/Axolotl/TRL/MLX、Apple Silicon 与 RTX 5090 |

### 2.3 「到底该不该微调？」2026 ROI 边界 `[实证]`

- **明确不推荐微调**：频繁变动的企业文档/FAQ 事实注入（优先长上下文 Prompt + Context Engineering + RAG）。
- **2026 明确胜出的 4 大黄金场景**：
  1. **大模型蒸馏到 0.6B–9B 小模型**：降本 10×、降延迟、私有化/端侧合规部署（如文档解析/分类/Text-to-SQL `distil-text2sql`）；
  2. **严格结构化输出、特定 MCP 工具调用与 Agent 闭环**：语法约束交给推理端解码，语义与规划交给微调 + 轻 RL（如 Cursor Tab 在线 RL 采纳率 +28%、Vercel v0 AutoFix）；
  3. **垂直风格、合规表达、低延迟推理压缩与特种 OCR/VLM**：如 `Swift-Qwen3.8-27B` 压缩 -58.3% thinking token 提速 1.95×、低质量票据/手写表单 OCR；
  4. **可控性对齐与私有内网去审查/离线推理**。

---

## 3. 2025–2026 竞品全景对比与护城河重定位

### 3.1 核心竞品全景对比矩阵（2026-12-29 实时核验）

| 工具 / 平台 | 类别 | 目标用户 | 许可 / 模式与热度 `[官方]` | 核心优势 | 短板 / 盲区 | 2025–2026 关键动作 `[官方]` |
| --- | --- | --- | --- | --- | --- | --- |
| **Unsloth (Core / Studio / Desktop)** | 开源框架 + 桌面端 | 个人开发者、新手、本地玩家 | Core Apache-2.0；**Studio/Desktop AGPL-3.0**；**85,649★** (`v0.1.943-beta`) | 2× 速度/省 70% 显存；三端桌面安装包；MLX + Dynamic 3.5 GGUF；NeMo Data Designer 造数；OS 沙箱 + MCP | Studio 为 AGPL-3.0 存传染风险；无 G1–G6 独立工程导出；无自租云卡 SSH 控制面；无 R2 泄漏退出码/R4 审批 | 2026-03 发 Studio；推原生 Desktop；集成 NeMo Data Designer 与 MLX |
| **LLaMA-Factory (+ EasyR1)** | 开源框架 + Gradio UI | 算法工程师、国内开发者 | Apache-2.0；**76,741★** (`v0.9.5`, 2026-05-30)；EasyR1 5,236★ | 中文心智与算法宽度强；双源 Hub；LLaMA-Board UI | v0.9.5 后大版本放缓；无原生 GRPO（拆至 EasyR1）、无 MLX、无原生 QAT/FP8 RL；无 Job 状态机/SSH 托管/泄漏门禁/独立工程 | 2025-02 发 EasyR1；2025-10 接 Megatron `mcore_adapter`；2026-05 发 v0.9.5 |
| **ms-swift 5.0 (+ TrainBench)** | 开源框架 + Web 工作台 | 国内企业/研究者、国产算力 | Apache-2.0；**16,385★** (`v5.0.0`, 2026-12-09) | 1000+ 模型 Day-0；国产 NPU 全覆盖；Megatron + Agentic RL + GKD；TrainBench 含 AutoResearch + `--mode remote` | 配置繁杂（v4/v5 双 CLI 迁移期），新手门槛高；强绑定 `ms-swift` 环境非独立工程；非直连任意 SSH 裸卡做指纹钉死与 `managed_venv` | 2026-12-09 发布 v5.0、TrainBench WebUI、AutoResearch 与 Tinker 兼容远程协议 |
| **Axolotl** | 开源框架 | 专业 ML 工程师、多卡集群 | Apache-2.0；**12,830★** (`v0.22.0`, 2026-12-14) | 特性快（NVFP4 MoE LoRA、FSDP2、CP、气隙离线、GGUF） | 无官方 WebUI/桌面端；无数据合成/蒸馏/Job 守护 | 新增 `agent-docs` 与 `config-schema` 面向 Coding Agent |
| **Oumi (+ FAiE)** | 开源栈 + 企业 Agent 平台 | OSS 研究者；商业大客 | OSS Apache-2.0 (**9,457★**)；FAiE 闭源商业 | 全栈 SFT/RL/Eval/Deploy；FAiE 全自动闭环 | 商业转向大客，个人/中小团队缺零门槛 GUI 与双源支持 | 主推 FAiE 商业平台 |
| **TRL (`huggingface/trl`)** | 开源后训练核心库 | Python 开发者、框架底层 | Apache-2.0；**20,118★** (`v1.20.0`, 2026-12-09) | 事实标准底层库；`AsyncGRPOTrainer`、`DistillationTrainer`、默认 `loss_type="dapo"` | 纯库无 WebUI、无数据管理/泄漏审计、无远端 SSH 调度 | 成为 `huggingface/skills` 默认训练引擎 |
| **torchtune / torchforge** | PyTorch 后训练库 | PyTorch 生态 | BSD-3-Clause；5,845★ / 710★ | 纯 PyTorch 配方 | **均已停止/暂停维护** | 末版 `v0.6.1` (2025-04)，收拢至 `torchtitan` |
| **verl / OpenRLHF / SkyRL** | 分布式 RL 框架 | 实验室、多卡集群 | Apache-2.0；24.7k★ / 10.2k★ / 2.6k★ | 大规模异步 GRPO/PPO/Agentic RL 吞吐 SOTA；SkyRL 含 Tinker 后端 `skyrl-tx` | 需多卡 Ray 集群，部署极重，不服务单卡 SFT 新手 | 分别至 `v0.10.0` / `v0.12.0` / `v0.5.0` |
| **Kiln AI** | 桌面 AI 研发工作台 | 产品/QA/应用团队 | 库 MIT；桌面**专有 EULA**；**5,370★** (`v1.3.1`) | 极佳 Eval Builder + 主题树合成 + Git 协作 + `/mcp` | **不内置本地/自租 GPU 训练执行器**（自训需导 JSONL 手跑 Unsloth） | 推 Eval Builder V2、MCP 与 Python 托盘+浏览器分发 |
| **HF AutoTrain / HF Skills + Jobs** | 云作业 + Agent 技能 | HF 生态、Coding Agent 用户 | AutoTrain **已停维**；`skills` Apache-2.0 (**11,584★**) | Coding Agent 一句话挑卡、跑训、Trackio 监控并推 Hub | 强绑 HF 商业算力与国内受限；自由脚本缺状态机/防泄漏/独立工程沉淀 | 2025-11 推 HF Skills，2026-02 联手 Unsloth 推广 |
| **LM Studio / Ollama** | 本地推理桌面/CLI | 本地模型终端用户 | Ollama MIT (**191,776★**)；LM Studio 专有 | 本地推理与分发霸主，Ollama Mac 切 MLX | **不做原生微调**（是 `ftflow` 下游导出终点） | 深化 Codex/Claude Code/MCP 集成 |
| **Tinker (Thinking Machines)** | 可编程托管训练 API | 算法工程师/自定义 RL | 闭源按百万 token 计费；cookbook Apache-2.0 (**4,489★**) | 免管 GPU，按 `$0.65/M` 训 Qwen4-35B MoE，新增 Serving | 无 GUI；数据需出境上传美企；强代码门槛；无法用本地/AutoDL 卡 | 2025-10 发布 Tinker；2026-12 推 Tinker Serving |
| **OpenPipe / ART** | Agent RL / Serverless RL | Agent 开发者 | `ART` Apache-2.0 (**10,981★**)；旧 `OpenPipe` 停更 | ART + RULER 降低多步 Agent GRPO 门槛 | 原 SFT 开源版停更，转向 W&B Serverless RL | **2025-09 被 CoreWeave 收购**并入 W&B Training |
| **Together / Fireworks / Predibase** | 托管微调云 | API / SaaS 团队 | 闭源云 | Post-Training SDK / Training API 支持自定义循环 | Fireworks 停旧 Managed SFT/DPO；**Predibase 官网 SSL 过期且 LoRAX 404** | 托管云全面退出简单 SFT 转向 Training API + RL |
| **SkyPilot / Modal** | 算力编排 / Serverless GPU | MLOps / 研发 | SkyPilot Apache-2.0 (**11,023★**, `v0.15.0`)；Modal 闭源 | 自动停机（远端侧）、跨云抢占、Modal 按秒计费零闲置 | 纯算力底座，无微调 Spec/数据工作台/泄漏审计/GUI | SkyPilot 2026 推 Agent Sessions 与 Scaling Autoresearch |
| **Runpod / Vast.ai / AutoDL** | 裸 GPU 租赁 | 个人/高校/SMB | 商业租赁 | 性价比高；Runpod/Vast.ai 已发官方 MCP/Skills | 无工程治理；AutoDL 禁自定义镜像且命令退出不自动关机 | Runpod 推 REST v2 `stopAt`；AutoDL 推 `autodl.art` Pro API |
| **细分爆款工具** | 数据/预检/MLX GUI | 垂直开发者 | `easy-dataset` **15,204★**；`can-i-finetune-this` 797★ | 文档转微调 QA 集、单卡显存预检极受欢迎 | 单点工具，无端到端生命周期与工程可复现闭环 | 持续验证痛点刚需 |

### 3.2 `ftflow` 护城河防御评级 `[推断]`

| 差异化支柱 | 防御评级 | 依据 |
| --- | --- | --- |
| **G1–G6 独立可复现工程导出（Apache-2.0）** | **高（强可防守）** | 全市场几乎唯一：Unsloth 导权重（Studio AGPL-3.0）、ms-swift 绑 `swift` CLI、Kiln 导 JSONL、Tinker/HF 绑云端。打包独立 Git 仓库 + 锁版本依赖 + 零泄漏证明 + `cmd.json`，直击企业交付与合规刚需 |
| **R1–R12 确定性安全执行内核** | **中高（需显性化）** | 针对 HF Skills / Autoresearch 自由拼 shell 的失控痛点，提供结构化工具、R2 零重叠阻断、R4 审批墙、R6 独占锁与白名单自愈 |
| **私域混合算力管家（本机 + AutoDL / Runpod / Vast.ai）** | **中（结构性优势）** | 精准覆盖“数据不能出境 + AutoDL 禁自定义镜像（`managed_venv`）+ 远端断连补收/防烧钱关机” |
| **中文双源 Hub（ModelScope + HF）** | **中（受 ms-swift 挤压）** | 单靠双源不足以构筑壁垒，须叠加轻依赖、AutoDL 极致体验、安全与独立工程交付 |
| **纯本地小白 GUI + 单引擎 SFT** | **低→中（高度受挤压）** | 已被 Unsloth Desktop 与 ms-swift TrainBench 两面夹击，不宜作唯一主轴 |

### 3.3 Top 5 战略威胁与 Top 5 差异化机会 `[推断]`

- **Top 5 威胁**：① Unsloth Desktop 全链路吞并本地个人开发者；② ms-swift 5.0 TrainBench + AutoResearch 在中文生态正面围剿；③ Coding Agent + Skills/MCP 绕过独立 WebUI；④ 单绑 LLaMA-Factory 0.9.5（纯 SFT/LoRA）的技术代差风险；⑤ Tinker 范式与 HF Jobs 对轻量/超大 MoE 场景的价格碾压。
- **Top 5 空白机会**：① **升级为 Coding Agent 时代的安全微调执行内核**（`SKILL.md` + 精简 `/mcp`）；② **垄断宽松许可下 G1–G6 独立工程工厂**；③ **做透私域 + 自租异构算力防烧钱管家**（含远端自动关机与大盘缓存）；④ **前移 Unsloth Core（Apache-2.0）+ TRL + MLX 多引擎**，贯通“蒸馏 → 快训 → 防泄漏评测 → Ollama/独立工程”；⑤ **打造受预算上限与回滚保护的 Safe-AutoResearch 过夜迭代循环**。

---

## 4. 2025–2026 后训练技术范式迁移（增量更新）

> 说明：基础 LoRA/QLoRA、DPO/ORPO/KTO、基础 GRPO 与 Liger/FA2/Packing 见前两篇调研，本节仅记录 **2025–2026 真正改变单机/自租云卡与 Mac 选型的新范式**。

| 范式迁移项 | 成熟度 | 硬件门槛 | 推荐开源栈（2026-12） | `ftflow` 时机 |
| --- | --- | --- | --- | --- |
| **可验证 RFT / GRPO-DAPO-GSPO（FP16/FP8 RL）** | Production-Ready | 12G (0.6–4B) / 16–24G (8–14B FP8) / 48–80G (32B) | `Unsloth` + `TRL v1.20`（默认 `loss_type="dapo"`）+ vLLM Standby | **M5（必做）** |
| **Rubric-as-Reward (RaR) & RULER 相对评委 RL** | Emerging → Prod | 24G (3–8B) / 48–80G (14–32B) + 评委 API | OpenPipe `ART v0.5.24`、`verifiers v0.5.2`、TRL | **M5（Grader DSL）/ v2.0（RULER）** |
| **小模型 Tool-Calling / MCP / `<think>` 控制** | Production-Ready | 12G (0.6–4B) / 24G (8–14B) | `Qwen3.5-0.8B~9B`、`Gemma 4 E2B/E4B`、`FunctionGemma-270M` | **M5（高 ROI 模板）** |
| **Synthetic Data 2.0（文档解析 → 声明式合成 → 失败驱动）** | Production-Ready | CPU/12G + 教师 API | `Docling v2.159.2` + `MinerU v4.5.6` + `NeMo Data Designer v1.2` | **M4-A（文档解析）/ v2.0（完整闭环）** |
| **Apple Silicon 原生 MLX 微调（替代 MPS）** | Production-Ready | M1–M5（24–128 GB 统一内存） | `mlx v0.33.0` + `mlx-lm v0.32.2` + `mlx-vlm v0.8.6` | **M5（必做替代 MPS）** |
| **TorchAO QAT + Dynamic 3.5 GGUF + imatrix** | Production-Ready | 16-bit 显存（12G ≤4B / 24G 8–12B） | `TorchAO v0.18` + `Unsloth QAT` + `llama.cpp v1.2` | **M5（导出保精度必选）** |
| **NVFP4 / MXFP4 训练加载 & Blackwell W4A4 推理** | Prod（推理）/ Emerging（训练） | 任意 N 卡训练；RTX 5050–5090 推理 | `Unsloth`（Triton ≥3.3）+ vLLM/SGLang | **M5（随 Unsloth 获得）** |
| **On-Policy Distillation (OPD) & 自蒸馏 SDFT** | Emerging | 12G (0.6B←1.7B 分块 3 GB) / 24–80G | `TRL v1.20 DistillationTrainer` / `experimental.sdft`、Unsloth | **v2.0（Distill 2.0）** |
| **VLM / 文档 OCR / `mmproj` 导出** | Production-Ready | 12G (4B / OCR 0.9B) / 24G (8–9B) | `Qwen3.5` / `Qwen3-VL` / `Gemma 4` / `PaddleOCR-VL-0.9B` + `libmtmd` | **M5（图文 + `mmproj`）/ v2.0（Vision RL/Omni）** |
| **多机异步分布式 RL / 100B+ MoE 单卡微调** | Research / Cluster | 4×–8× H100/B200 | `verl` / `SkyRL` / `Tinker` | **Do Not Chase** |

### 4.1 关键技术要点速览

- **RFT / RLVR 数值与接口收敛** `[官方/论文]`：
  - **OpenAI RFT 声明式 Grader DSL** 成为事实抽象（`string_check` / `text_similarity` / `python` 沙箱 / `score_model` Rubric / `multi` 加权），让小白无需手写 reward function；
  - **RaR**（arXiv `2507.17746`）与 **OpenPipe RULER**（组内相对排序免标注）把 RL 泛化到开放式业务任务；
  - **TRL `v1.20.0`** 默认 `loss_type` 已从 `grpo` 切为 `dapo`，原生支持 GSPO、CISPO 与 `AsyncGRPOTrainer`；
  - **FP16 显著优于 BF16 做 RL**（arXiv `2510.26788`，2025-10）：BF16 7-bit 尾数引起训练-推理引擎 logprobs 失配并在长 rollout 中滚雪球崩溃，FP16（10-bit 尾数）大幅稳定梯度范数；RTX 40/50 消费卡可跑 Unsloth **FP8 RL**（`Qwen3-1.7B` 仅 5 GB、`Qwen3-8B` 实测 16 GB、`Qwen3-14B` 适配 24 GB L4）。
- **Agentic / Tool-Calling 小模型专项** `[官方/论文]`：
  - 2026-12 HF 月下载显示主力小模型已集中于 **`Qwen3.5-4B`（3.40M/月）**、**`Qwen3.5-9B`（2.92M/月）**、**`Gemma 4 E4B`（3.03M/月）**、**`gpt-oss-20b`（4.73M/月，原生 MXFP4）** 与 **`FunctionGemma-270M`**；`Llama 4 Scout`（109B MoE，83.9k/月）不适合单消费卡目录；
  - 约束解码（GBNF / xgrammar）负责 100% 语法合法，微调负责字段语义与多步规划；必须对 `role: tool` 返回消息做 loss masking（`label=-100`），并加入追问/报错重试/拒调负样本（`TOUCAN` `2510.01179`、`MCP Tool Descriptions Are Smelly` `2602.14878`）；
  - 混合模型必须混入 `<think>` 样本并检测 **Thinking Leakage**（`2610.14270` / `2609.28682`），防非思考模式下泄漏推理内容破坏 JSON 解析。
- **Synthetic Data 2.0 与文档解析** `[官方]`：
  - **Docling `v2.159.2`**（72.6k★，纯 CPU 友好通用文档）+ **MinerU `v4.5.6`**（88.6k★，中文复杂 PDF/表格/公式，Basic 包 ~400 MB）+ **NVIDIA NeMo Data Designer `v1.2.0`**（arXiv `2609.17699`，声明式 DAG + MCP 录制）构成新主力；**Meta Synthetic Data Kit**（停于 2025-10）与 **DataDreamer**（停于 2025-02）已停滞，不予依赖。
  - 核心工作流：`Parse → 章节级切分（先切防泄漏）→ Persona/场景锚定生成 → Grounding 校验 / 拒绝采样 → 评测错题簇失败驱动定向合成`。
- **Apple Silicon MLX vs PyTorch MPS** `[官方]`：
  - `mlx v0.33.0`（JIT 融合、梯度重算、M5 Int8 NAX）、`mlx-lm v0.32.2`（4/6/8-bit QLoRA/LoRA/DoRA/Full，`64 GB M4 Max` 跑 `Qwen3-4B` q4 达 134.5 tok/s）、`mlx-vlm v0.8.6`（原生支持 VLM 的 SFT/DPO/ORPO/GRPO/PPO/ASR）。
  - 24 GB Mac 从 PyTorch MPS 约 1.5–3B LoRA 跃升至 MLX **7–9B QLoRA 稳跑**，64–128 GB Mac 可跑 **32B QLoRA** `[推断/官方]`。注意关注 `mlx-lm#1185`（Metal 描述符泄漏）与 `#654`（先 `--dequantize` 再 fuse）等已知坑。
- **QAT、NVFP4/MXFP4 与 Dynamic 3.5 GGUF** `[官方/论文]`：
  - TorchAO `v0.18` + Unsloth 一键 QAT 在 16-bit 权重下训练（恢复 Gemma3-4B GPQA 66.9% 量化损失）；Gemma 4 全系自带官方 QAT 权重；
  - `load_in_4bit="nvfp4"/"mxfp4"` 任意 N 卡可训（`Qwen3-1.7B` 显存 10.2 → 8.4 GB，`gpt-oss-20b` 在 4090/5090 提速 27%–28%）；Blackwell RTX 50 原生 W4A4 推理提速至高 2.5×；
  - 传统均匀 `Q4_K_M` 在长上下文/MoE/Agent 任务易崩，应结合 **项目自有 `valid.jsonl` 生成 imatrix 校准** 与动态混精度量化。
- **On-Policy Distillation (OPD) 与 SDFT** `[官方/论文]`：
  - 离线教师蒸馏存在复合误差；OPD 用学生自采样 + 开源教师逐 token Reverse KL，Qwen3 报告实测仅耗 RL **1/10 算力（1,800 vs 17,920 GPU-h）反超 AIME'24（74.4% vs 67.6%）**；Unsloth 分块蒸馏把 `Qwen3-1.7B→0.6B` 显存压至 **3 GB**；**SDFT**（`2601.19897`）无需更大教师即可自蒸馏防遗忘。局限：闭源 API 不开放任意前缀全词表 `logprobs`，OPD 适用于开源/自托管教师。
- **VLM 五大工程深坑** `[官方/推断]`：
  - ① 通用图文冻结 Vision Encoder，OCR/医疗/工业缺陷放开 Vision LoRA；② 动态分辨率（NaViT）必须设 `min_pixels`/`max_pixels` 防视觉 token 爆炸 OOM，升级 `profile.py` 统计分辨率；③ 防图片解压炸弹与路径穿越，保持 G1–G6 相对路径自包含；④ Vision GRPO 须用 Unsloth 权重共享或 `mlx-vlm`；⑤ **`llama.cpp libmtmd` 必须双文件导出主模型 `.gguf` + `mmproj-*.gguf`（保持 `f16`/`q8_0`）**，否则丢视觉能力。

---

## 5. AI-Native 控制面、云卡 FinOps、跨平台打包与实验追踪

### 5.1 MCP vs CLI vs `SKILL.md`（OpenRouter 2026-11 实测）`[官方]`

- **实测数据**（2026-11-11，同一任务）：纯 CLI **1,421** input tokens ｜ `SKILL.md` **3,315** tokens ｜ 挂载 46 工具 MCP Server **59,417** tokens（工具定义每轮占 19,436 tokens，冗长返回占 20,400 tokens）。
- **`ftflow` 最优分层策略**：
  1. **P0（零新依赖，优先落地）**：产出标准 **`skills/ftflow/SKILL.md`**（`agentskills.io` 规范）并裁剪 `ftflow ... --json` 摘要输出（单次 `≤4 KB`），立刻让 Claude Code / Cursor / Codex / Antigravity 按 L1→L2→L3 安全编排，严禁拼裸训练命令（R3）。
  2. **P1（按需挂载）**：参考 Kiln `v1.3.1` 与 MLflow 3.x，在 FastAPI 控制面挂载可选 Streamable HTTP `/mcp`（仅绑 `127.0.0.1`，支持 `FTFLOW_MCP_READ_ONLY=1`），**严禁全量注册 26 个 `TOOL_REGISTRY` 工具**，裁剪至 **≤8–10 个粗粒度异步工具**；L3 高危动作立即返回 `{job_id, status, approval_id, web_url}` 走 R4 人工审批。
  3. **分工**：内置 `ChatView` 服务 P0 小白；`SKILL.md` + `/mcp` 服务 P1 开发者与外部 Coding Agent。

### 5.2 生产 Trace → 微调数据飞轮（借壳不重造）`[官方/推断]`

- OpenPipe 已于 **2025-09-03 被 CoreWeave 收购**并入 W&B Training 转向 GRPO；Langfuse（39.2k★）与 Arize Phoenix（12.9k★）已是重型全栈平台。
- **`ftflow` 最高 ROI 做法**：① 在 `PlaygroundPanel` 增加「采纳 / 修正回答 → 写入不可变 `datasets/source/` 新版本或回归评测候选池」（遵守 R2）；② 在上传向导新增 **Langfuse / Arize Phoenix / OpenAI-JSONL / LiteLLM Trace 导入器**（含重复 system prompt 剥离与 PII 风险检测）；③ 新增纯公式 **「API vs 微调小模型月度成本与回本周期估算卡」**。**绝不自研生产反向代理网关或多人标注后台**。

### 5.3 云卡 FinOps 与防烧钱护栏 `[官方/推断]`

- **已核验原语**：Runpod REST API v2 支持 **`stopAt` 死人开关时间戳**（失联 ~90s 自动停机，运行期可续租）+ **`restarts`**（退出即停）+ Network Volumes（`$0.09/GB/月`）；SkyPilot `autostop`/`autodown` 在远端本地守护（笔记本合盖不失效）；AutoDL `autodl.art` 提供 7 个应用实例 API，但官方明示 **`start_command` 退出不自动关机**；Modal 按秒计费（T4 `$0.54/h`、L4 `$0.74/h`、L40S `$1.99/h`、H100 `$4.29/h`）。
- **`ftflow` 两步演进（不引 SkyPilot/dstack 重依赖）**：
  1. **P0（最先落地）**：在 `deploy/remote_agent.py` 新增 **远端侧 `post_job_action: "none" | "shutdown_after_idle"` + `idle_grace_minutes` + `max_runtime_minutes`**，并自动探测大盘挂载点（`/root/autodl-tmp` / `/workspace`）重定向 `HF_HOME`/`MODELSCOPE_CACHE`/`HF_DATASETS_CACHE`/`PIP_CACHE_DIR`，预设 `HF_HUB_DISABLE_XET=1` 兜底。
  2. **P1（薄 HTTP `ProviderAdapter`）**：纯 `urllib`/`httpx` 对接 **Runpod REST v2 + AutoDL `autodl.art` + Vast.ai**（`reliability >= 0.98`），实现网页选卡、费用预估审批、持久化缓存卷复用与完成关机。

### 5.4 Windows 跨平台与桌面打包现实 `[官方]`

- **原生训练现状**：`bitsandbytes 0.51.0` 与官方组织 `triton-lang/triton-windows 3.9.0` 已可用，但 FlashAttn / DeepSpeed / vLLM / 多进程 DataLoader 在原生 Windows 仍脆；**WSL2** 几乎 100% 复现 Linux 生态。
- **代码签名残酷现实**：Microsoft **Artifact Signing（`$9.99/月`）个人开发者认证仅限美国与加拿大（排除中国大陆）**；微软 2024 年起**取消 EV 证书即时 SmartScreen 信誉**；Windows 11 开启 Smart App Control（SAC）会硬拦截未签名应用；macOS 15+ 取消右键绕过 Gatekeeper，须 `$99/年` Apple Developer 公证。
- **竞品选型实证**：直接竞品 **Kiln AI**（5,370★）弃用 Tauri/Electron，选用 **Python 系统托盘 + 内嵌 Uvicorn + 浏览器**；`ComfyUI Desktop` 用 Electron + `bootstrap-python` + `uv`。
- **`ftflow` M4 分档落地（A2）**：
  - **M4-A（先行）**：修复 7 类 POSIX 阻塞 + **系统托盘 + 自动弹浏览器 / Edge `--app` 独立窗口 + `uvx ftflow` / WinGet / Homebrew Cask**（绕过浏览器 MOTW SmartScreen 蓝屏，避开 WebKitGTK/WKWebView 三端兼容泥潭）；Windows 本地训练明确定位 **云卡优先（0 MB 下载）→ WSL2 推荐 → 原生 Windows CUDA 实验性**（禁 DeepSpeed/FA2，`num_workers=0`）。
  - **M4-B（按需后置）**：开源合规就绪后以 **Tauri 2 + `python-build-standalone` + `uv`**（严禁 PyInstaller `--onefile` 防 Defender 误报与冷启动慢）配合 **SignPath Foundation 免费签名** 打包 Win/macOS。

### 5.5 轻量实验追踪对比 `[官方]`

| 工具 | 2026-12 版本与热度 | 架构与依赖体量 | LLaMA-Factory / Agent 生态 | 结论 |
| --- | --- | --- | --- | --- |
| **MLflow 3.x** | `3.19.0` / 30.8k★ | 默认切 SQLite；**File Store 标为待废弃**；PyPI **61 个依赖** | 支持 `report_to: mlflow`、含实验性 MCP | **不引入控制面**（过重且原计划存储废弃） |
| **HF Trackio** | `0.47.1` / 1.8k★ | 本地优先 SQLite；核心约 **10 包**（`[mcp]` 可选） | 原生 `report_to: trackio`、`--json` CLI、`/mcp` + Skill 下发 | **国际/Agent 首选透传插件** |
| **SwanLab** | `0.10.7` / 4.5k★ | 本地离线 + 国内云；核心约 **18 包** | 原生 `--use_swanlab`、`SwanLab-Skill` | **国内/中文首选透传插件** |
| **`ftflow` 内置** | 已落地 | `experiments/exp-NNN/*.json` + `state/jobs.db`（**0 新依赖**） | 驱动 Web 曲线、`rules.py` 与 G1–G6 独立契约 | **保留为默认唯一真源** |

---

## 6. 本仓代码现状与能力缺口审计（`HEAD a3dc402` 实测）

> 本节全部行号与状态基于 2026-12-29 只读代码审计 `[实测]`。`bash scripts/fitness_check.sh` 实测退出码 0。

### 6.1 PRD v1.0 M1–M3 落地矩阵与未闭环断点

- **M1-A~E / M2-A~C**：对应 ADR-0024~0031 均已落地（幂等键已补齐至 `routes_targets.py:191-201`、`routes_code.py:168-207`、`routes_projects.py:1109-1151`），仅存两处局部留白：
  - **`REQ-EXP-102`**：五族 Modelfile 模板已落（`src/ftflow/core/model_export.py:79-238`），但 `src/ftflow/core/llama_cpp.py:4-6, 29, 59-66, 167, 174-190` 中 `RELEASE_MANIFEST` 的 `url`/`sha256` 均为空、`verified=False`、`PINNED_TAG="unverified-2026-12-26"`，`install_llama_cpp(confirm=True)` 必抛 `EXIT_PREFLIGHT(10)`（亦见 `AGENTS.md §1.3`）。
  - **`REQ-ONB-003` 系统 `keyring`**：`pyproject.toml:9-16` 零 `keyring` 依赖，目前凭据存受忽略 `0600` 文件 `secrets.json`（`core/settings.py:300-315`）。
- **M3-A/B（`REQ-CLOUD-001/002/003`）**：代码已落地（含 Wave 重构补齐 `deploy/remote_agent.py:56, 736-781` 的 `podman`/`docker stop -t`），但 ADR-0032:240 与 ADR-0033:138-142, 226-227 明确记录全程仅在无 GPU VM 离线验证，**AutoDL/Runpod 真机、`cu118/121/124` wheel、Docker 多卡 `--gpus` 与 `managed_venv` 引导均未实测闭环**。
- **M3-C（0% 落地）**：
  - **`REQ-CLOUD-004`（远端导出回传与清理）**：`src/ftflow/api/routes_export.py:60-71` 无 `target` 字段、`:394-397` 写死本机执行、`:456-491` 无云端清理路由；`src/ftflow/core/model_export.py:492-529` 仅支持本机；`src/ftflow/deploy/dispatch.py:199-248` 写死 `"kind": "train"`；`src/ftflow/deploy/remote_agent.py:1105-1246` 无导出流式与清理接口；`web/src/components/ExportDeployPanel.tsx:38-45, 556-652` 无目标选择与回传交互。
  - **`REQ-EVAL-103`（远端 GPU Playground 代理）**：`src/ftflow/api/routes_playground.py:54-62` 无 `target`、`:114-118, 178-187` 写死 `127.0.0.1`、`:410-440` 仅起本机进程；`src/ftflow/deploy/` 零 SSH 端口转发或推理代理实现；`web/src/components/PlaygroundPanel.tsx:48-58, 403-428` 无远端算力切换。
- **前期两篇调研未落地 P0 项**：① 起跑预检缺 chat template + EOS + pad + 全零 `<tool_call>` 一致性校验；② 数据管线缺 5–20% 通用重放混入与遗忘风险提示；③ 合并/量化后自动复测门禁未接入导出流；④ `src/ftflow/core/eval_report.py:629-630` LLM Judge 仅单次随机翻面，未落实 MT-Bench 交换顺序双评与自偏好检查；⑤ `templates/project/build_data.py.tpl:242-257` 构建期仅精确 SHA-256 去重（缺 MinHash/LSH 近似去重）。

### 6.2 M4 Windows 原生跨平台 7 类硬 POSIX 阻塞

| 模块 / 文件:行号 | POSIX 硬编码 / 阻塞点 | 难度 |
| --- | --- | --- |
| `supervisor/monitor/evaluator.py:16, 295` | 顶层 `import fcntl` + 阻塞式 `LOCK_EX` | 低 |
| `core/_runner_metrics.py:618, 622, 646, 660, 711, 713` | 导入期默认 `sig = signal.SIGKILL`；硬用 `os.killpg` / `start_new_session` / `pass_fds` | 中 |
| `core/locks.py:60, 96, 122-124` + `core/platform_ops.py:17-31` + `supervisor/service.py:369` + `worker.py:59-68` + `core/sweep.py:278` | ① `edit:{name}` / `signal:{job_id}` / `remote:{alias}` 含冒号（NTFS 报 `WinError 123`）；② `pass_fds` 在 Windows `Popen` 抛 `ValueError`；③ `msvcrt.locking` 不支持共享锁（破 `shared:gpu-all`） | 高 |
| `supervisor/service.py:75, 107, 136, 188, 325, 367, 541, 656, 663, 736` + `worker.py:161, 855` + `daemon.py:138, 154, 182, 238, 388, 394` | 依赖 `ps`、`os.killpg`/`getpgid`/`getpgrp`、`os.waitpid(WNOHANG)`、`SIGKILL`；Windows `os.kill(pid, SIGTERM)` 直接强杀违背优雅停机 | 高 |
| `deploy/_remote_ssh.py:41-45, 57, 304, 340-341, 644-658, 709, 718, 811, 832-838` + `core/settings.py:300-315` | `pty.openpty()` + `termios TIOCSCTTY`、`ControlMaster` Unix socket 复用、`os.chmod(0o600)` 在 Windows 为空操作导致 OpenSSH 拒密钥及 `secrets.json` 误报权限告警 | 中高 |
| `core/hardware.py:129-146` + `core/_runner_runtime.py:49` + `core/runtime_plan.py:30, 407` + `adapters/llamafactory.py:37, 68` + `core/llama_cpp.py:59-79` | `_memory_gb()` 缺 Windows；写死 `bin/python` / `bin/llamafactory-cli`；`llama_cpp` 缺 `windows-x86_64` 与 `.exe` | 低 |
| `templates/project/launch.sh.tpl` + `core/verify.py:33-37` + `serve/app.py.tpl:120` + `hooks/pre-commit:1` + `.github/workflows/ci.yml:12, 67` | G2 强制 README 含 `bash launch.sh --dry-run`；`serve/app.py.tpl` 空闲退出发 `SIGTERM`；`pre-commit` 为 `#!/bin/sh`；CI 仅 `ubuntu-latest` | 中 |

### 6.3 M5 四处单引擎 / 纯文本扩展瓶颈

1. **单例端口与引擎形状耦合**：`src/ftflow/core/ports.py:80, 104-124` 仅持单个 `_engine_adapter` 且契约绑死 YAML + CLI 二进制；`core/paths.py:22-23` 遗留 `RECIPE_PATH = "recipes/llamafactory_sft.yaml"`；`core/generator.py:72-100, 183-244` 硬编码 LF 键；`templates/project/train/train.py.tpl:20-21`、`supervisor/worker.py:22, 86, 99`、`evaluator.py:31` 直接引用 `llamafactory`；`core/spec.py:286, 334-343` 锁定 `SUPPORTED_BACKENDS = ("llamafactory",)`。
2. **Spec 强锁单步 `sft`**：`core/spec.py:284, 313-343` 与 `core/generator.py:285-295` 双层拦截非 `sft` 与 `len(steps) > 1`；缺 VLM 模态、DPO `beta`/`loss_type`/`ref_model`、GRPO `reward_fn`/`num_generations`、`Source.type="modelscope"`。
3. **数据/审计/评测/服务全链路纯文本**：`templates/project/build_data.py.tpl:117-208, 883-904` 强制 `content: str` 与 `sharegpt`；`core/importer.py:46-48`、`core/profile.py:49-56`、`core/audit.py:58-126` 仅处理纯文本；`eval.py.tpl:28` 与 `serve/app.py.tpl:31, 53, 467-468` 硬编码 `AutoModelForCausalLM` 与 64 KiB 请求体上限；`core/model_export.py:79-238` 无 VLM `mmproj` 路径。
4. **选型器纯文本与线性显存公式**：`core/selector.py:64-68, 349-356` 忽略 `cutoff_len`、DPO ref、GRPO rollout 与视觉 token；`MODEL_CATALOG`（20 项，`:135-271`）100% 纯文本；`adapters/llamafactory.py:486` `METRIC_KEYS` 未采集 DPO/GRPO 指标。

### 6.4 显著架构资产与维护债

- **高复用资产**：零棘轮 `fitness_check.sh` 与 `core/ports.py`；受控 Agent 工具边界（Pydantic `extra="forbid"`、L1/L2/L3 审批指纹、零 `shell=True`）；零假阴性泄漏审计 `core/audit.py`；`Decimal` 分币种蒸馏引擎 `runtime/distill.py` + 5 个无环子模块；带注入转义的 LLM Judge；纯标准库 `deploy/remote_agent.py`；极轻依赖面（控制面 6 运行依赖 + 前端 2 运行依赖）。
- **维护债**：Wave 5 后仍有 17 个 Python 文件与 8 个 TSX 组件超 1,000 行（最大 `agent/dataset_hub.py` 1,584 行、`api/routes_projects.py` 1,422 行、`DataLabPanel.tsx` 1,658 行、`TargetsPanel.tsx` 1,446 行）；部分门面保留兼容私有符号透传；`core/` 与 `templates/project/` 双写同步且双配方并存；CI 缺 Windows/macOS 与 Playwright 浏览器 E2E，VM 基线仍留 2 failed + 1 时序抖动（`AGENTS.md §1.1`）。

---

## 7. 修订后的四阶段发展路线图（已拍板）

### 阶段 0：立即收敛（M3-C 闭环 + 静默翻车防呆 + Coding Agent 零依赖破圈）
1. **M3-C 与真机闭环**：实现 `REQ-CLOUD-004`（云端合并/GGUF 导出回传与清理确认）与 `REQ-EVAL-103`（SSH 隧道代理远端 GPU Playground）；在真实 AutoDL + Runpod 完成端到端冒烟，并将三项社区刚需固化进 `deploy/remote_agent.py`：① **远端侧任务完成/空闲自动关机**；② 自动探测大盘（`/root/autodl-tmp` / `/workspace`）重定向缓存；③ 默认注入 `HF_HUB_DISABLE_XET=1` 兜底。
2. **封堵 P0-1 / P0-3 静默翻车**：起跑预检新增 Chat Template / EOS / `<think>` / 全零 `<tool_call>` 嵌入静态安检；导出流强制 **FP16 反量化合并 + 合并前后抽样一致性验真**；联网录入 `llama.cpp` 真实 SHA-256；修复 `eval_report.py` 双向换序 LLM Judge。
3. **零依赖生态破圈与 ROI 守门**：发布 `skills/ftflow/SKILL.md` 并裁剪 `ftflow ... --json`（单次 `≤4 KB`）；配方增加可选 `report_to` 透传（**SwanLab / HF Trackio**，零控制面依赖）；`PlaygroundPanel` 增加「采纳/修正 → 沉淀不可变数据集新版本」；上线纯公式 **API vs 微调小模型月度成本回本估算卡** 与微调前基座 Prompt 基线体检。

### 阶段 1（M4-A 瘦身先行）：跨平台内核 + 轻量桌面交付 + 云卡 FinOps + 文档造数
1. **7 类 POSIX 阻塞重构**：锁名转义去冒号 + Win32 `LockFileEx` 共享锁 + 取消 `pass_fds` 改由子进程自持锁；Windows 进程组与优雅停机；禁 `ControlMaster` + `icacls` + `SSH_ASKPASS`；新增跨平台 `launch.py` 与三端 CI。
2. **轻量化分发（先于 Tauri）**：交付 Python 系统托盘 + 自动弹浏览器 / Edge `--app` 独立窗口 + `uvx ftflow` / WinGet / Homebrew Cask；Windows 本地训练明确为 **云卡优先（0 MB 下载）→ WSL2 推荐 → 原生 Windows CUDA 实验性**。
3. **极薄云卡 FinOps API 适配器**：纯 HTTP 接入 **Runpod REST v2**（`stopAt` 死人开关 + `restarts` + Network Volume）、**AutoDL `autodl.art` API**、**Vast.ai API**。
4. **非结构化文档 → 数据集工作台**：接入 `Docling`（通用 CPU 友好）与可选 `MinerU 4.5`（中文复杂 PDF/表格/公式 ~400 MB 轻包），实现「拖入 PDF/DOCX/MD → 章节级切分防泄漏 → 衔接现有两阶段合成」。

### 阶段 2（M5 多引擎跃迁）：`unsloth_trl` + `mlx` + 白话 RFT + Tool-Calling + VLM
1. **解除单引擎 / 单步耦合**：`core/ports.py` 升级为多后端路由（`llamafactory` / `unsloth_trl` / `mlx`）；Spec 放开多阶段链路（如 SFT → DPO/GRPO）；目录更新至 `Qwen3.5-0.8B~9B`、`Qwen3-VL`、`Gemma 4 E2B/E4B`、`FunctionGemma-270M`、`gpt-oss-20b`、`PaddleOCR-VL-0.9B`；显存公式纳入 `cutoff_len`/rollout/视觉 token。
2. **双线核心新后端**：`unsloth_trl` Adapter（CUDA：DAPO/GRPO 默认 `dapo` + FP16 防失配 + RTX 40/50 FP8 RL + NVFP4/MXFP4 + TorchAO QAT）；`mlx` Adapter（Apple Silicon `mlx-lm`/`mlx-vlm` 取代 PyTorch MPS）。
3. **三大高 ROI 2026 场景**：白话化 RFT 声明式 **Grader DSL**（精确匹配/正则/JSON Schema/Python 沙箱/Rubric Judge）；**Agentic Tool-Calling 一等模板**（`role: tool` loss masking、`<think>` 配比与 Thinking Leakage 检测）；**VLM 图文闭环 + `libmtmd` 双文件（主模型 + `mmproj`）GGUF 导出 + `valid.jsonl` imatrix 校准量化与导出后自动复测门禁**。

### 阶段 3（v2.0 护城河放大）：Safe-AutoResearch + 飞轮 + 精简 `/mcp` + Distill 2.0
1. **Safe-AutoResearch 有限预算过夜循环**：依托不可变 `vNNN`、只读 R2 评测集、R4 预算墙与 `exp-NNN` 证据链，支持「目标指标 + 硬预算上限（如 ¥30 / 5 轮）→ 失败驱动定向合成 + 调参 + 挑优 → 随时回滚」。
2. **基座换代一键重训回归套件**：产出「旧微调 vs 新基座裸跑 vs 新基座微调」三方业务回归报告。
3. **FastAPI 精简 `/mcp` + 外部 Trace 飞轮**：挂载可选 Streamable HTTP `/mcp`（≤8–10 个粗粒度异步工具，L3 必走 R4 审批）；新增 Langfuse / Arize Phoenix / OpenAI-JSONL Trace 导入器（含脱敏检测）。
4. **Distill 2.0（OPD + SDFT）与进阶**：接入开源/自托管 vLLM 教师逐 token OPD 与无教师 SDFT 防遗忘；按需引入 OpenPipe RULER 相对评委、多轮 MCP 环境 RL、以及开源签名（SignPath Foundation）就绪后的 **M4-B Tauri 2 + `python-build-standalone` + `uv` 桌面壳**。

---

## 8. 明确不做清单（Do Not Chase）

1. 不自研生产 LLM 反向代理网关或多人人工标注平台（对接 Langfuse / Phoenix 导出即可）。
2. 不将 MLflow（61 依赖）、SkyPilot 或 dstack 重型编排树引入控制面。
3. 不追多机分布式 Ray/Megatron RL 集群与 100B+ 超大稀疏 MoE 单卡微调（留给 `verl` / `SkyRL` / Tinker）。
4. 不把 26 个内部工具全量塞进 MCP，不向外部 Agent 放开绕过 R4/R6 的同步执行或自由 shell。
5. 不用 PyInstaller `--onefile` 打包侧车，不尝试原生 Windows 全量适配 DeepSpeed/FlashAttn2，不集成已停滞的 DataDreamer / Meta Synthetic Data Kit。
6. 不在 M3 真机闭环与高风险代码债消化前无限横向摊大饼。

---

## 9. 风险与开放问题

| 项 | 现状与风险 | 复核方式 / 归口 |
| --- | --- | --- |
| **AutoDL / Runpod 真机闭环** | ADR-0032/0033 仅无 GPU VM 离线验证，`cu118/121/124`、Docker `--gpus`、`managed_venv`、遥测待实测 | 阶段 0 在真实 AutoDL + Runpod 验收后移出 `AGENTS.md §1.3` |
| **Apple Silicon MLX 坑点** | `mlx-lm#1185` Metal 描述符泄漏、`#654` 4-bit fuse 掉点 | M5 `mlx` Adapter 落地时强制先 `--dequantize` 合并并跑内存回归 |
| **RTX 50 Blackwell (`sm_120`) 与 FP8 RL** | 需 CUDA 12.8+/13 与 Triton ≥3.3；T4/RTX 30 无硬件 FP8 Tensor Core | M5 能力声明矩阵按算力版本显式 gating |
| **Docling / MinerU 依赖体积** | 直接塞入控制面会破坏 6 运行依赖轻量化优势 | M4-A 采用可选 extra 或独立隔离解析进程（待 ADR 确认） |
| **单人维护体量（17.4 万行）与测试盲区** | 17 个超千行 Python 文件、8 个超千行 TSX；缺 Windows/macOS CI 与真实浏览器 E2E | M4-A 建三端 CI；按改动渐进瘦身巨石组件，避免大重写 |
| **原 `PRD §13` 开放问题建议收口** | `OQ-04`（Windows 路径）→ 定稿云卡优先/WSL2 推荐/原生实验性；`OQ-05`（签名）→ M4-A 避签名，M4-B 走 SignPath 免费签名；`OQ-06`（VLM 首批）→ `Qwen3.5-4B/9B`、`Qwen3-VL`、`Gemma 4 E4B`、`PaddleOCR-VL-0.9B` | 随 PRD v1.1 修订定稿 |

---

## 10. `AGENTS.md` 与 `docs/spec/prd-v1.0.md` 定向修订草案

> **状态声明**：以下为按 A4 决策产出的**待确认修订草案**。本轮未修改 `AGENTS.md` 与 `docs/spec/prd-v1.0.md` 正文；待用户审阅拍板后，另起提交同步更新。

### 10.1 `AGENTS.md` 逐行定向修订草案（零模糊词、遵守 `§0.3` 作废留痕）

| 行号 / 位置 | 现行文本关键片段 | 建议替换稿（可直接落盘） | 原因 |
| --- | --- | --- | --- |
| L9 元信息表 | `基线日期 \| 2026-12-28` | `基线日期 \| 2026-12-29` | 同步调研与事实复核日期 |
| L11 元信息表 | `项目定位 \| Agent-native 微调工程生成与执行平台：生成可独立运行的训练工程，调度/托管/SSH 远端执行、蒸馏与对比；Agent 规划诊断，Runtime 执行` | `项目定位 \| 双轮驱动：保留小白 Web 引导，主轴为外部 Coding Agent 安全执行内核（SKILL.md / 精简 /mcp）+ G1–G6 独立工程交付 + 自租云卡管家；Agent 规划诊断，Runtime 执行` | 落实 A1 战略定位 |
| L44 `§1.1 技术栈` | `LLaMA-Factory 0.9.5（Unsloth 顺延 M8）……；计划：MLflow file store` | `LLaMA-Factory 0.9.5（~~Unsloth 顺延 M8~~ → M5 规划 Unsloth+TRL 与 Apple Silicon MLX，2026-12-29）……；~~计划：MLflow file store~~ → 内置 exp-NNN 真源 + 配方可选透传 SwanLab/Trackio（2026-12-29，MLflow 3.x File Store 废弃且依赖 61 包）` | 落实 A2/A3 纠偏 |
| L46 `§1.1 构建与依赖` | `uv build 未验证` | `~~uv build 未验证~~ → CI 已验 wheel 与资源打包（2026-12-29，见 .github/workflows/ci.yml）` | 修复与 CI 实测漂移 |
| L52 `§1.1 训练环境` | `macOS 仅 MPS ≤1B LoRA（禁 QLoRA，.cache/modelscope 存 Qwen2.5-0.5B）` | `macOS 现状 MPS 宿主 LoRA（按统一内存预算估算，禁 QLoRA，.cache/modelscope 存 Qwen2.5-0.5B）；M5 规划原生 MLX Adapter 取代 MPS（解锁统一内存 QLoRA/VLM，2026-12-29）` | 对齐 PRD §8.3 #8 与 A3 |
| L56 `§1.1 M1/M2/M3 底座` | `复核方式：单测与 node web/scripts/check_*.mjs`；未标 M3-C 未完 | 末尾补充 `；M3-C（REQ-CLOUD-004/REQ-EVAL-103）待落地`；复核方式改为 `单测、Vitest 与 node web/scripts/check_hygiene.mjs` | 对齐代码实测 |
| L66 `§1.3 待验证区` | 仅含 `llama.cpp 在线摘要` | 新增一行：`| M3-A/B 真实云卡 GPU 端到端闭环 | 仅无 GPU VM 离线验证，cu118/121/124、Docker --gpus、managed_venv 与遥测未真机跑通 | 在 AutoDL 与 Runpod 实测 ftflow train --target 并附日志 | 阶段 0 验收前 |` | 固化未验真事实 |
| L231 `§5.3 #3 实验追踪` | `复用 MLflow（规划中），不自研 tracking 表` | `~~复用 MLflow（规划中）~~ → 内置 exp-NNN 真源 + 配方可选透传 SwanLab/Trackio（2026-12-29），不自研 tracking 表` | 落实 A3，去过时规划 |
| L234 `§5.3 #6 macOS 本机` | `单测/API/GUI/CLI + ≤1B LoRA（禁 QLoRA）；NVIDIA 显存结论仅 Linux 训练机` | `单测/API/GUI/CLI + 宿主 LoRA（现行 MPS 按统一内存估算禁 QLoRA；M5 切 MLX 解锁 QLoRA，2026-12-29）；NVIDIA 显存结论仅 Linux 训练机` | 消除与 PRD §8.3 #8 矛盾 |

> 预算校验：上述替换仅净增 1 行，总行数预计约 **333 行 / ~25 KiB**，远低于 `≤360 行 / <30 KiB` 目标与 `≤400 行 / <32 KiB` 上限。

### 10.2 `docs/spec/prd-v1.0.md` 逐节定向修订草案（建议以 PRD v1.1 或修订附录落地）

| 章节 / 行号 | 修订内容 | 涉及决策 |
| --- | --- | --- |
| 元信息表 (L6–15) & §1.3 (L44) | 产品主张升级为「双轮驱动」：小白轻 Web + 外部 Coding Agent 安全执行内核 + G1–G6 独立工程 + 自租云卡防烧钱管家；里程碑更新为 `阶段 0/M3-C → M4-A → M5 → v2.0（含按需 M4-B）` | A1, A2 |
| §2.1 (L55–61) & §12.1 (L321–327) | 增补阶段 0 / M3-C（远端导出/试聊、远端自动关机与大盘缓存、模板/全零 token 安检、FP16 合并验真、`SKILL.md`、SwanLab/Trackio、ROI 测算）；拆出 M4-A（跨平台内核 + 托盘/浏览器 `--app` + WinGet/`uvx` + WSL2 优先 + 云卡 FinOps API + Docling/MinerU 文档造数）与 M4-B（Tauri 2 + SignPath 按需后置）；升级 M5（`unsloth_trl` + `mlx` + Grader DSL RFT + Tool-Calling + VLM/`mmproj` + imatrix/QAT/NVFP4） | A1, A2, A3 |
| §3 非目标 (L80) | **移除**「非结构化文档（PDF / Word / Markdown / TXT）自动抽取为 SFT 问答」；**增补** 6 条明确非目标（生产反向代理网关、MLflow/SkyPilot/dstack 重依赖、多机 Ray RL 与 100B+ 单卡 MoE、MCP 全量裸露 26 工具、PyInstaller `--onefile` 与原生 Windows DeepSpeed/FA2） | A3 |
| §4 角色 (L87–91) | 新增 **P3 外部 Coding Agent**（Claude Code / Cursor / Codex / Antigravity）：经 `SKILL.md` + `ftflow --json` 或精简 `/mcp` 编排，严格受 R1–R12 / R3 / R4 约束，L3 仅返回审批单号 | A1 |
| §8.1 桌面方案对比 (L222–229) | 将方案 A 细分为 **A1（M4-A 托盘 + 浏览器 `--app` + WinGet/`uvx` 先行）→ A2（M4-B Tauri 2 + `python-build-standalone` + `uv` + SignPath 按需演进）**，写入 Artifact Signing 仅限美加、EV 证书 2024 起取消即时 SmartScreen 信誉的核验结论 | A2 |
| §10 依赖清单 (L287–300) | 移除 MLflow；增列 `docling` / 可选 `mineru`（评估隔离进程防膨胀）、`mlx-lm` / `mlx-vlm`（仅 macOS 训练环境）、`unsloth` / `trl`（仅 CUDA 训练环境）、`swanlab` / `trackio`（仅生成工程可选依赖） | A3 |
| §13 开放问题 (L383–388) | 归档定稿 **`OQ-04`**（Windows：云卡优先 → WSL2 推荐 → 原生实验性）、**`OQ-05`**（签名：M4-A 托盘/WinGet 避签名，M4-B 走 SignPath）、**`OQ-06`**（首批 VLM：`Qwen3.5-4B/9B`、`Qwen3-VL`、`Gemma 4 E4B`、`PaddleOCR-VL-0.9B`） | A2, A3 |

---

## 11. 参考来源清单

> 全部外部来源均由 5 个并行研究代理于 **2026-12-29** 实时检索与核验。

### 竞品与生态
- Unsloth（85,649★, `v0.1.943-beta`）& Studio AGPL-3.0：https://github.com/unslothai/unsloth ｜ https://github.com/unslothai/unsloth/blob/main/studio/LICENSE.AGPL-3.0 ｜ https://unsloth.ai/docs/desktop.md ｜ https://unsloth.ai/docs/new/studio/data-recipe.md
- LLaMA-Factory（76,741★, `v0.9.5`）& EasyR1：https://github.com/hiyouga/LlamaFactory ｜ https://github.com/hiyouga/EasyR1
- ms-swift 5.0（16,385★, `v5.0.0`）& TrainBench：https://github.com/modelscope/ms-swift ｜ https://modelscope.github.io/ms-swift-space/en/webui/quick-start/
- Axolotl / Oumi / TRL / torchtune / torchforge：https://github.com/axolotl-ai-cloud/axolotl ｜ https://github.com/oumi-ai/oumi ｜ https://github.com/huggingface/trl ｜ https://github.com/meta-pytorch/torchtune ｜ https://github.com/meta-pytorch/torchforge
- verl / OpenRLHF / SkyRL / OpenPipe ART / verifiers：https://github.com/verl-project/verl ｜ https://github.com/OpenRLHF/OpenRLHF ｜ https://github.com/skyrl-project/SkyRL ｜ https://github.com/OpenPipe/ART ｜ https://github.com/PrimeIntellect-ai/verifiers
- Kiln AI（5,370★, `v1.3.1`）& AutoTrain & Easy-Dataset & Ollama：https://github.com/Kiln-AI/Kiln ｜ https://kiln.app/install.md ｜ https://github.com/huggingface/autotrain-advanced ｜ https://github.com/ConardLi/easy-dataset ｜ https://ollama.com/blog/mlx
- Tinker / CoreWeave 收购 OpenPipe / Together / Fireworks / SkyPilot / Modal：https://thinkingmachines.ai/tinker/ ｜ https://www.coreweave.com/news/coreweave-to-acquire-openpipe-leader-in-reinforcement-learning ｜ https://docs.fireworks.ai/fine-tuning/fine-tuning-models.md ｜ https://github.com/skypilot-org/skypilot ｜ https://modal.com/pricing
- Agent Skills & AutoResearch：https://agentskills.io ｜ https://github.com/huggingface/skills ｜ https://openrouter.ai/blog/insights/mcp-vs-cli-vs-skills/ ｜ https://github.com/karpathy/autoresearch

### 社区痛点一手 Issues 与文章
- 模板/`<think>`/`<tool_call>`/EOS：`peft#4130`、`trl#5471`、`trl#5138`、`LlamaFactory#7905/#8219/#8365/#8634/#9092`、`ms-swift#5507/#8448`、`axolotl#3453`、`llama.cpp#20837`
- 合并/量化/Ollama/LoRA 服务：`peft#2321/#2764`、`mlx-lm#654`、`LlamaFactory#7238/#10169`、`unsloth#2009/#2290/#2933`、`ms-swift#3974/#5450/#8469`、`evalscope#1302`、`datasets#7480`
- 环境与硬件：`flash-attention#1560/#1763`、`bitsandbytes#1492/#1510/#1849`、`pytorch#154329/#178079`、`mlx-lm#1185/#1206`、`triton-lang/triton-windows`
- 权威文章与云卡文档：Thinking Machines *LoRA Without Regret*（https://thinkingmachines.ai/blog/lora）｜ *Stop Using Ollama*（https://sleepingrobots.com/dreams/stop-using-ollama/）｜ *Fixing Tool-Call Accuracy in vLLM*（https://www.ubicloud.com/blog/fixing-tool-call-accuracy-in-vllm）｜ Bartowski GGUF layout maps（https://huggingface.co/blog/bartowski/per-tensor-layout-maps-for-gguf-quantization）｜ HN `47246296` / `44206198` / `46055734` / `50427900` / `50676292` ｜ AutoDL 官方文档（`qa1`、`save_money`、`daemon`、`network_turbo`、`huggingface`、`local_disk`、`autodl.art/docs/app_api/`）｜ Runpod Lifecycle Controls（https://docs.runpod.io/pods/pod-lifecycle.md）

### 2025–2026 后训练论文与技术底座
- RFT / Rubric / RL 数值：`2507.17746`（RaR）、`2611.39795`（RAR^2）、`2605.20164`、`2605.31584`、`2510.26788`（FP16 vs BF16 RL）、https://platform.openai.com/docs/guides/graders
- Tool-Calling / Thinking：`2510.01179`（TOUCAN）、`2602.14878`、`2610.41479`（EvoMCP）、`2508.18773`（ThinkDial）、`2610.14270` & `2609.28682`（Thinking Leakage）
- 文档解析与合成 2.0：https://github.com/docling-project/docling ｜ https://github.com/opendatalab/MinerU ｜ https://github.com/NVIDIA-NeMo/DataDesigner（`2609.17699`）｜ https://github.com/bespokelabsai/curator
- MLX / QAT / NVFP4 / Dynamic GGUF：https://github.com/ml-explore/mlx ｜ https://github.com/ml-explore/mlx-lm ｜ https://github.com/Blaizzy/mlx-vlm ｜ https://unsloth.ai/docs/basics/dynamic-3.0-ggufs.md ｜ `2509.23202` ｜ `2609.39223`
- OPD / SDFT / VLM：Thinking Machines *On-Policy Distillation*（2025-10-27）｜ `2601.19897`（SDFT）｜ `2603.25562` ｜ `2511.21631`（Qwen3-VL）｜ `2510.14528`（PaddleOCR-VL）｜ `2510.18234`（DeepSeek-OCR）｜ `2507.15846`（GUI-G^2）｜ `ggml-org/llama.cpp` `docs/multimodal.md`
- 桌面签名与实验追踪：Tauri v2 Signing（https://v2.tauri.app/distribute/sign/windows/ & `macos/`）｜ Microsoft Artifact Signing Quickstart（https://learn.microsoft.com/en-us/azure/artifact-signing/quickstart）｜ https://signpath.org/ ｜ MLflow Backend Store（https://github.com/mlflow/mlflow）｜ HF Trackio（https://github.com/gradio-app/trackio）｜ SwanLab（https://github.com/SwanHubX/SwanLab）
