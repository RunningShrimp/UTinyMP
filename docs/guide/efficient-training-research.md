# 效率优化前沿调研：更快、更省资源地提升模型性能

> 调研日期：2026-11-12。第二轮调研，由 5 个并行 agent 分头检索（训练侧优化、PEFT 前沿与架构、高效 RL 与推理、社区/业界实践、2025-2026 前沿论文），本文为综合稿。
>
> 前置文档：[finetune-research.md](finetune-research.md)（微调流程与算法总览）。本文只补「效率」主题，不重复第一轮基础内容。
>
> 服务对象：model_train_framework——单机 NVIDIA 12G 消费卡（RTX 40 系 Ada）、LLaMA-Factory 0.9.5、Unsloth 排 M8。
>
> 事实分级：**论文**（arXiv 可溯源）/ **官方**（repo、文档、技术报告）/ **社区**（博客、论坛实践）/ **推断**（估算，需实测）。来源清单见 §11。

## 目录

1. [效率的四个维度](#1-效率的四个维度)
2. [训练侧算力与显存优化](#2-训练侧算力与显存优化)
3. [PEFT 前沿与默认配方修正](#3-peft-前沿与默认配方修正)
4. [架构与基座选择](#4-架构与基座选择)
5. [高效 RL 后训练](#5-高效-rl-后训练)
6. [推理侧优化与测试时算力](#6-推理侧优化与测试时算力)
7. [业界与社区实践](#7-业界与社区实践)
8. [2025-2026 前沿论文速览](#8-2025-2026-前沿论文速览)
9. [与本平台的映射（按优先级）](#9-与本平台的映射按优先级)
10. [开放问题](#10-开放问题)
11. [参考来源](#11-参考来源)

---

## 1. 效率的四个维度

「更快、更省、更好」不是一件事，是四个可分别优化的预算：

| 维度 | 优化对象 | 代表技术 | 本平台可落地度 |
| --- | --- | --- | --- |
| 训练算力 | 每 token 的 FLOPs / 吞吐 | Liger、packing、torch.compile、Muon（预训练） | **高** |
| 训练显存 | 权重/优化器/激活 | QLoRA、8-bit Adam、gradient checkpointing、GaLore 系 | **高**（12G 卡的第一约束） |
| 数据效率 | 达到目标质量所需的数据量 | 数据筛选、合成数据、配比优化、蒸馏 | **高**（质量>数量已被反复验证） |
| 推理算力 | 每 query 的服务成本与延迟 | 量化、投机解码、KV cache 优化、测试时算力分配 | **中高**（部署模板层） |

核心结论（贯穿全文）：**固定算力下，数据侧改进的收益已被开源界复现验证大于换架构**（Stanford Marin 8B 复现：架构照抄 Llama 3.1、纯数据侧改进，平均分 66.6 vs 65.3）；**参数量与推理时算力可互换**（小模型 + 长思考/投票可胜大模型，Snell et al.）。

---

## 2. 训练侧算力与显存优化

### 2.1 各项技术要点

| 技术 | 原理一句话 | 收益（标来源） | 12G Ada 卡结论 |
| --- | --- | --- | --- |
| **Liger Kernel** | Triton 融合/分块算子（RMSNorm/RoPE/SwiGLU/Fused Linear CE 等），FLCE 不物化 `[tokens×vocab]` logits | 吞吐 +20%、显存最高 -60%（官方 README + 论文 2410.10989）；多 LM head 场景 -80% | **可用，首选**。LF `enable_liger_kernel: true`；Qwen2.5 已覆盖；与 `use_unsloth` 二选一 |
| Cut Cross Entropy（Apple） | CE 按需流式加载 logits 行 | 损失计算显存最高 -24x（论文 2411.09009） | 不单独接入——Liger FLCE 已获等价收益 |
| Flash Attention 2 | 注意力显存线性化 | A100 达理论峰值 50-73% | **上限就是 FA2**（Ada 支持） |
| FA3 / FA4 | Hopper / Blackwell 专属 kernel | FA3 较 FA2 1.5-2x；FA4 较 cuDNN 至多 1.3x | **不适用**（硬件限定） |
| FlexAttention | `score_mod/mask_mod` 描述任意掩码，编译生成近 FA 级 kernel | A100 达 FA2 前向 90%（PyTorch 官方） | 非标准掩码才需要；LF 的 neat packing 走 FA2 varlen，用不上 |
| torch.compile | 图编译融合 kernel；reduce-overhead 模式用 CUDA Graphs | GPT 训练负载额外 +70-100%（build-nanogpt）；torchtune+Liger 至多 +52% 提速、-46% 显存 | **部分适用**：编译数分钟起步；变长序列反复重编译；LF 未文档化（HF 继承参数，未验证） |
| FP8 训练 | GEMM 8-bit 浮点 + 细粒度缩放 | DeepSeek-V3：FP8 GEMM 较 BF16 约 2x、通信 -50%（论文 2412.19437） | **不适用**：LF 的 fp8 参数按 Hopper 判定；**bf16 是消费卡正解** |
| 8-bit Adam | 优化器状态分块量化 | 状态 -75%，精度无损（Dettmers/bnb） | **可用**：`optim: adamw_8bit / paged_adamw_8bit`，全参 FT 首选 |
| GaLore / BAdam / APOLLO | 梯度低秩投影 / 块坐标 Adam / 低秩辅助空间 | GaLore 8-bit 总显存 -63.3%、4090 全参预训练 7B（论文 2403.03507）；APOLLO 更省（MLSys 2025） | 部分适用：LF `use_galore/use_badam/use_apollo`；**不与 LoRA 同用**；≤4B 优先 |
| Muon 系 | 2D 权重正交化更新 | Moonlight：同算力省 52% tokens（论文 2502.16982）；Kimi K2 用 MuonClip 15.5T tokens 零 loss spike | **预训练利器，微调未成熟**；LF 未内置（已查，无） |
| 1-bit Adam | warmup 后状态压 1-bit | 主要省分布式通信 | 不适用（单卡通信收益为零） |
| gradient checkpointing | 重算换激活 | 全量激活 -75~85%、约 +30-40% 时间；每 4 层选择性 -30% 显存 +10-15%（PyTorch 博客） | 已默认开 |
| packing | 拼接样本消 padding | 填充浪费 50-89%，打包后约 2x 提速（arXiv 2107.02027） | **可用**：`packing: true` + `neat_packing: true`（FA2 varlen 阻断跨样本注意力） |
| QAT / TorchAO | 训练时插假量化 | 量化部署不掉点；axolotl/Unsloth 已集成 | LF 无 QAT（已查，无）；列后续里程碑 |
| CPU offload（ZeRO-Offload） | 优化器状态+梯度进内存 | 显存大降、步时间上升 | 全参 FT 兜底；`deepspeed_stage: 2/3` |

### 2.2 显存瓶颈判断

- **全参 + AdamW**：每参数 16-20 B，参数侧永远主导 → 治理靠 LoRA / 优化器量化 / offload。
- **LoRA/QLoRA**：优化器只剩 MB 级，**激活主导** → 治理靠 gradient checkpointing、降 `cutoff_len`/batch、Liger FLCE（砍的正是激活侧大头 logits）。平台 ≤1B/7B-QLoRA 场景全部属于后者。

### 2.3 12G 单卡可落地优化开关清单

| 优先级 | 技术 | LF 参数 | 预期收益 | 前置条件 |
| --- | --- | --- | --- | --- |
| P0 | Liger Kernel | `enable_liger_kernel: true` | 吞吐 +20%、显存 -40~60% | 模型在 Liger 支持列表；0.9.5 兼容性实测（社区有 liger 0.3.0 报错 issue #5542） |
| P0 | FA2 + bf16 | `flash_attn: fa2`、`bf16: true` | 长序列线性显存；权重减半 | fp16/bf16 |
| P0 | packing | `packing: true` + `neat_packing: true` | 短样本 SFT 提速至多 ~2x | 配合 `cutoff_len` |
| P0 | 8-bit AdamW | `optim: adamw_8bit` | 优化器状态 -75% | 全参 FT 用 |
| P1 | GaLore/APOLLO | `use_galore` / `use_apollo` | 全参 FT 显存 -60%+ | 不与 LoRA 同用；训练变慢 |
| P1 | CPU offload | deepspeed zero2/3 配置 | 全参 FT 兜底 | 系统内存足够；步时间上升 |
| P2 | torch.compile | `torch_compile: true`（HF 继承） | 至多 +50% | **未验证**；先小模型试 default 模式 |
| P2 | Unsloth | `use_unsloth: true` | 宣称 2-5x / 省 50-70% | 仅 LoRA/QLoRA；M8 专项评估 |

已查，无（LF 0.9.5 不支持）：CCE、Muon、QAT、sequence parallelism、fp8（main 分支 `fp8` 参数要求 Hopper）。

---

## 3. PEFT 前沿与默认配方修正

### 3.1 2024-2026 新 LoRA 研究

| 方法 | 出处 | 一句话原理 | 值得跟进？ |
| --- | --- | --- | --- |
| LoRA-GA | NeurIPS 2024（2407.05000） | 首批梯度 SVD 初始化 BA，第一步梯度对齐全参；纯初始化改动、零推理开销 | **跟进**：可做 recipe 默认项；PEFT 未内置，需自实现 |
| LoRA-Pro | ICLR 2025（2407.18242） | 闭式解修正 A/B 梯度，等效梯度最优逼近全参；PEFT SOTA | 中期观察：要换优化器，侵入性强 |
| HydraLoRA | NeurIPS 2024 Oral | 共享 A、多 B 当专家 + router | 多域混合数据场景跟进 |
| MoSLoRA | EMNLP 2024 | A、B 间加可学习 mixer；推理可合并零开销 | 低优先 |
| VeRA | ICLR 2024 | 共享冻结随机矩阵，只训缩放向量 | 不跟进：省参数不省显存，瓶颈不在 adapter 参数量 |
| KaSA / LoRA-Dash / SVFT | ICLR 2025 等 | SVD 动态选择 / 斜杠算子 / 稀疏 ΔW | 不跟进：计算成本高或收益有限 |

### 3.2 两组最重要的实证结论（平台默认值的直接依据）

**Raschka 系列（数百次实验，社区+其博客附论文）**：
- LoRA 追平全参的条件：**所有层挂 adapter**（不只 attention）+ 略多数据/epoch；
- **rank 8-16 通常够**，加大 rank 不涨反过拟合；学习率比 rank 更值得调；
- QLoRA vs bf16 LoRA：质量差距很小，显存 -47%、时间 +30%。

**《LoRA Without Regret》（Thinking Machines / John Schulman 团队，2025-09，注意不是 Raschka）**：
- rank 1→512 扫描：SFT 高秩有帮助但很快饱和；**推理/RL 任务 rank≈9 就够**；
- 低秩约束不是瓶颈，**学习率才是**——LoRA 最优学习率约为全参的 10 倍；
- 同等质量下省约 1/3 算力。

**平台默认 recipe 修正（推断自上述结论）**：`rank=16`、LoRA lr ≈ 全参 10×、`target_modules`=全部线性层、显存余量充足用 bf16 LoRA、受限用 QLoRA。

### 3.3 QLoRA 争议与边界

- QLoRA 原论文「追平 16-bit」只在 **7B/13B** 给出证据，33B/65B 明示未确立——引用时不能丢限定。
- 《LoRA vs Full FT: An Illusion of Equivalence》（2410.21228）：LoRA 更新集中 attention、对 MLP 影响小，**代码类任务与灾难性遗忘场景 LoRA 劣于全参**。
- 社区合流结论：QLoRA「追平全参」在小模型小任务近似成立、非普适；**资源允许时优先 bf16 LoRA**。

---

## 4. 架构与基座选择

### 4.1 MoE

| 模型 | 总参/激活 | 报告数字 |
| --- | --- | --- |
| DeepSeek-V3 | 671B / 37B | 2.788M H800 GPU-hours（≈$557.6 万，仅正式训练）；MLA + FP8 + 无辅助损失负载均衡 |
| Qwen3-MoE | 30B-A3B / 235B-A22B | MoE 用**约 10% 激活参数**追平同代稠密基座 |
| Mixtral 8x7B | 46.7B / 12.9B | 每 token 成本 ≈13B 模型，性能对标 Llama 2 70B |

**微调 MoE 的社区实践**：Unsloth Faster MoE 全专家各挂 LoRA（省约 35% 显存、约 2x，官方口径）；只训 router 激活到的专家省显存但收敛差——**共识是全专家挂 LoRA + router 不训**。显存特点：**全部专家权重都要常驻**，Qwen3-30B-A3B QLoRA 实测约 63 GB（社区）——**12G 卡微调 30B 级 MoE 不可行**，本平台列为不适用，仅作观察项。

### 4.2 高效注意力架构（对训练显存帮助有限，对推理成本影响大）

| 架构 | 现状 | 量化结论 |
| --- | --- | --- |
| GQA | Llama3-70B 等标配 | **KV cache 缩 8x**，uptraining 后质量 ≈ MHA |
| MLA（DeepSeek） | vLLM 原生支持 | **KV cache 压缩约 93%**；TransMLA 可把 GQA 模型转 MLA |
| 滑窗（Gemma3） | 5 局部+1 全局交替 | 4B 起上下文 128K，KV 显存显著下降 |
| 混合线性注意力（MiniMax-01 / Kimi Linear） | 每 N 层线性配 1 层 softmax | Kimi Linear：KV cache -75%、1M 上下文解码吞吐 6x（2510.26692） |
| Mamba 混合（Jamba/Zamba） | 定长状态替代 KV cache | 256K 上下文 KV 约 4 GB |

**平台启示（推断）**：架构本身不进改造范围，但**基座推荐清单应把「KV cache 友好架构」写进选择判据**——QLoRA + GQA/MLA 基座是 12G 卡长上下文微调的现实最优组合。

### 4.3 长上下文训练

- RoPE scaling 家族：PI → NTK-aware → **YaRN**（约 1000 步微调大幅扩窗，ICLR 2024）→ **LongRoPE**（扩到 2048k，仅需 256k 微调千步，ICML 2024）。
- Ring Attention / context parallelism 是多卡技术，单卡不适用。
- **12G 卡舒适区**（社区）：7B QLoRA + bf16 LoRA 在 8k-16k 序列；32k+ 需 Unsloth 类优化或降到 3B/4B 基座。YaRN 式扩窗可做 recipe 可选项。

### 4.4 小模型趋势（平台目标区间 ≤4B）

| 模型 | 杠杆 |
| --- | --- |
| Phi-4 14B | 合成数据占训练大头 + 课程学习（官方报告 2412.08905） |
| SmolLM3 3B | 数据配方全开源 + 双模式推理 |
| Qwen3-0.6B/1.7B | 旗舰管线蒸馏到小尺寸，同档领先 |
| Gemma3 1B/4B | 蒸馏 + 5:1 滑窗 + 128K 上下文 |

**社区基准结论**：Distill Labs 2025-12（12 小模型 × 8 任务）：**Qwen3-4B 是微调最优基座**；Oumi（2025-10）：小模型微调后在专项窄任务上大幅超通用大模型。0.6B-4B QLoRA 全部能进 12G 显存预算——正是本平台目标区间。

---

## 5. 高效 RL 后训练

### 5.1 RL 训练框架

| 框架 | 定位 | 核心效率设计 |
| --- | --- | --- |
| **verl**（字节，HybridFlow 2409.19256） | 通用 RL 参考实现，至 671B/数百卡 | **3D-HybridEngine**：训练/生成共享同批 GPU，免独立 rollout 集群；TinyZero/DAPO/Search-R1 均基于它 |
| **OpenRLHF** | Ray+vLLM 经典架构 | 较 DeepSpeed-Chat 快 1.22-1.68x（EMNLP 2025） |
| **AReaL**（清华+蚂蚁，2505.24298） | **全异步**解耦 | 7B/32B 数学推理比同步系统快至 **2.77x** |
| **SkyRL**（Berkeley） | Agent RL（多轮+工具） | 异步流水线；SWE-Bench Verified 39.4% |
| **TRL GRPOTrainer** | 最易上手，**单卡即可跑**（官方） | 支持 vLLM colocate（同卡分时复用） |

**单卡/小团队选型**（社区共识）：单卡 Unsloth；≤2 卡求简单 TRL；要性能与 recipe 用 verl；agent 多轮看 SkyRL。

### 5.2 GRPO 效率改进线（算法修正零额外成本，应直接内置）

| 方法 | 改了什么 |
| --- | --- |
| **Dr.GRPO**（2503.20766） | 去掉长度/std 归一化偏差——长度偏差让模型「写长答案占便宜」，白花 rollout token |
| **GSPO**（2507.18071，Qwen3 采用） | 重要性采样 token 级→**序列级**，MoE 更稳、序列更短 |
| **CISPO**（2506.13585，MiniMax-M1） | 保留低概率「反思 token」的更新，标准 clip 会整段丢弃 |
| **DAPO**（2503.14476） | Clip-Higher 防熵坍缩 + **Dynamic Sampling**（过滤全对/全错零梯度组）+ token 级损失 |

### 5.3 rollout 是瓶颈，省它有三条路

verl 官方实测 DAPO-32B 中 **rollout 占总时长约 70%**（部分场景超 90%，社区）：

1. **异步 rollout**：AReaL 全解耦（2.77x）；verl one-step-off 容忍一步陈旧换重叠。
2. **部分 rollout**：截断未完成序列下轮续跑——APRIL（2509.18521）平均 +22.5%、最高 +49.5% 吞吐。
3. **off-policy 复用**：高奖励轨迹回放重训（RLEP/SPIRE）。

### 5.4 RLVR 消费卡实践（社区）

| 配置 | 显存 |
| --- | --- |
| Qwen3-2B GRPO+LoRA（Unsloth） | **8 GB** |
| Llama-3.1-8B / Phi-4-14B GRPO（vLLM offload） | ~15 GB |
| Qwen2.5-3B verl GRPO+LoRA | 单卡 24G 稳 |
| 7-8B 全参/LoRA | 40-80 GB |

结论：**0.5B-4B GRPO 在 12G 卡可行**（LoRA/QLoRA + 小组大小 num_generations=8 起步；组大小直接乘在 rollout 量上，是单卡第一压缩对象）。**7B 边缘可行**。

### 5.5 RLVR 失败模式与对策

- **Reward hacking**：模型钻判分器漏洞 → 判分器鲁棒化（规范化、多形式比对）+ 随机抽检；已有「对判分器 fuzzing」研究（2606.01066）。
- **熵坍缩**：探索消失 → Clip-Higher（DAPO）、熵正则（STEER 2510.10150）。
- **零方差组浪费**：全对/全错组无梯度 → Dynamic Sampling 过滤重采。

---

## 6. 推理侧优化与测试时算力

### 6.1 投机解码

| 方法 | 原理 | 加速比 | 备注 |
| --- | --- | --- | --- |
| EAGLE-3 | 特征级自回归 draft | **3.0-3.4x**（batch 1）；vLLM 官方「最高 2.5x」 | vLLM/SGLang 生产可用 |
| MTP（DeepSeek-V3） | 预训练内置多 token 预测头作自 draft | 第二 token 接受率 85-90%，TPS ~1.8x | R1 继承；引擎原生支持 |
| n-gram / prompt-lookup | 免训练草稿 | 代码与重复结构文本有效 | **不想养 draft 的零成本选项** |
| Medusa | 多解码头+树注意力 | 2.3-3.6x | 思路已并入各大引擎 |

注意：**微调改了主模型，draft 头必须重训**（分布强耦合；SpecForge 可训）；高并发时投机收益被验证开销挤占。

### 6.2 引擎与 KV

- **vLLM vs SGLang**：vLLM 覆盖最广、通用负载稳健；SGLang RadixAttention 在多轮/共享前缀场景领先（前缀密集负载可达 5x；H100 每百万 token 成本 $0.44 vs $0.61，社区实测）。
- **prefix caching**：前缀可复用负载上吞吐 **+250%**（社区实测）。
- **FP8 KV cache**：KV 显存近半、大幅增加可并发上下文（社区）。
- MLA 是换架构才有（存量模型享受不到）；KV 量化（FP8/INT8）是无改动方案。

### 6.3 推理量化（Ada 12G 推荐配置，社区共识）

| 模型 | 推荐 | 显存 | 上下文 |
| --- | --- | --- | --- |
| 7B | INT4 AWQ/GPTQ 或 FP8 | ~4-5 GB / ~8 GB | 16k+ / 受限 |
| 14B | 仅 INT4 | ~8-9 GB | 4-8k |

引擎 vLLM/SGLang + prefix cache + FP8 KV；单用户低并发可用 llama.cpp GGUF Q4_K_M。NVFP4 仅 Blackwell 有效（无本平台意义）。

### 6.4 测试时算力（把预算从参数挪到推理时）

- **Snell et al.**（2408.03314，ICLR 2025）：compute-optimal 测试时缩放（best-of-N + 过程验证器 + 按题分配预算）可让小模型胜过大至 **7-18x** 的模型。
- **s1**（2501.19393）：1K 样本 SFT + budget forcing，32B 超 o1-preview（论文口径）。
- **反直觉结论**：《The Sequential Edge》（2511.02309）同等算力下**顺序自修正优于并行 self-consistency**；社区有「短链更准 ~34%」实测——预算该花在**挑答案**（verifier/投票）而非拉长生成。
- 《Scaling over Scaling》（2505.20522）：内部 test-time scaling 有平台期——评测预算不要无限堆。

**平台启示**：12G 卡的正确姿势 = 小模型（0.5-4B）+ RLVR/蒸馏训长思考 + 推理时 best-of-N/多数投票；**评测管线应补 best-of-N 投票模式**，并记录「长度-准确率曲线」而非单点。

---

## 7. 业界与社区实践

### 7.1 竞赛赢家配方（小算力高收益的实证）

| 案例 | 配方 | 关键启示 |
| --- | --- | --- |
| **AIMO Prize 1 冠军** NuminaMath（2024） | DeepSeekMath-7B-Base（数学持续预训练的小模型，试过 20B/33B 均不敌）+ 两阶段全参 SFT（CoT 数十万对→TIR 6 万条三轮清洗）+ 推理 vLLM 采样 N=48 多数投票 | **赢在数据管线而非模型选择**；4 个内部验证集 × 5-10 seeds 防对公榜过拟合 |
| **AIMO Prize 2 冠军** NemoSkills（NVIDIA，2025） | Qwen2.5-14B + OpenMathReasoning 约 320 万题管线（AoPS 抽题、R1/QwQ 生成解、正确性过滤）+ GRPO + 多数投票 | 同上；另有一支**季军完全不微调、纯推理优化**——小算力下推理侧优化优先 |
| Stanford **Marin 8B 复现**（2025-05） | 架构照抄 Llama 3.1 8B，12.75T tokens，改进全在数据侧（混合比、microannealing 70/15/15、Markdown 化） | 平均分 66.6 vs Llama 3.1 的 65.3（双方都有污染，打折看）；**「换数据不换架构」被复现验证**；发现：缺 few-shot 格式对齐的「高质量」数据反而损害任务表现 |

### 7.2 社区方法论

- **Hamel Husain / Eugene Yan「评测驱动微调」**：先对约 100 条日志做人工误差分析 → 失败模式转成 eval（checklist/LLM judge 并对齐人工标注）→ 再决定要不要微调。微调是「固化领域行为」的手段而非起点。
- **Raschka / Labonne / Unsloth / LLaMA-Factory 官方指南**的公共交集：r=16 起步、LoRA lr≈1e-4（全参 1e-5 量级）、8-bit AdamW 不掉点、数据必须套模型自身 chat template 并正确追加 EOS、优先高质量小数据集。
- LLaMA-Factory 社区 issues 最常见问题是**数据集格式准备**而非训练本身。

### 7.3 业界成本数据

| 项目 | 数字 | 来源 |
| --- | --- | --- |
| DeepSeek-V3 训练 | 2.788M H800 GPU-h ≈ **$557.6 万**（不含研发试错） | 官方报告 2412.19437 |
| Kimi K2 | 「$4.6M」系媒体消息，CEO 明言非官方 | Yicai |
| Llama 3 | 增益主要来自**数据**而非架构；数据质量好故超出 Chinchilla 最优继续训 | 官方报告 2407.21783 |
| 云微调定价 | OpenAI GPT-4o $25/1M tokens；Together 7B LoRA $0.48/1M；全参约为 LoRA 2.5 倍 | 官方定价页 |
| **自托管 12G 卡**（推断） | 整卡 ~285W ≈ ¥0.16/小时；7B QLoRA 一万条 ×2 epochs（约 3-8 小时）电费 <¥1.5；同量级 Together ≈ $9.6、OpenAI ≈ $500 | 推断 |

结论：**单次实验成本差 1-3 个数量级，12G 卡边际成本近零**——支撑「评测驱动、多轮小实验」路线。

### 7.4 数据筛选与合成数据实践

- LLM 打分过滤范式已被多篇论文验证：AlpaGasus（52K→9K 反超 Alpaca）、QuRating、Ask-LLM、NVIDIA Nemotron-CC（分类器集成+合成）、AI2 Dolma 全开源工具链。
- **反身性警告**：《Data-Quality Illusion》——分类器过滤并非普适有效，需按任务验证。
- 合成数据：Phi-4 约 40% 训练 token 为合成（400B 合成 token、50 类数据集、课程化）；Persona Hub（10 亿 persona）被 Phi-4 采纳。**小模型靠高合成配比+课程学习抗衡大模型，是官方验证过的路线。**
- 配比：领域 SFT 混 **5%-30% 通用重放数据**防遗忘（社区常用 80/20）；配比最优解可用验证 loss 自动求解（DMO，2508.11953）；更小学习率本身就能显著缓解通用能力退化（ICLR 2026）。

### 7.5 垂直领域实战模式（社区）

| 任务 | 模式 |
| --- | --- |
| 结构化抽取/JSON | 几百到几千条 schema 样例微调 7-8B 即逼近大模型，主收益是部署成本 |
| 领域问答 | **「微调管行为、RAG 管事实」**——事实类走 RAG（可溯源可更新），行为/格式/话术走微调，两者叠加 |
| 数学/代码推理 | 领域持续预训练打底 + CoT→工具推理两阶段 SFT（NuminaMath 路径） |
| 翻译 | 多语言质量评分筛选平行语料；12G 卡规模化案例已查，无 |

### 7.6 失败模式合集（社区反复报告）

1. **灾难性遗忘** → 混通用重放、降 lr、LoRA 本身忘得少（2405.09673）、模型合并。
2. **模板错位/EOS 丢失** → 生成停不下来（Ollama 固定 2048 截断是典型症状）；Unsloth 排障页第一常见问题。
3. **小数据过拟合** → 大 rank + 多 epochs 是组合性错误；对策=多验证集多 seed。
4. **数据泄漏/基准污染** → Open LLM Leaderboard v2 改版动因；平台 R2 审计方向正确。
5. **微调后 vLLM 部署掉点** → 导出后必须在目标推理栈复测（Unsloth issue #3227），不能只看训练侧指标。
6. **盲目堆「高质量」数据** → 缺格式对齐的高质量数据损害任务表现（Marin 教训）。

### 7.7 单卡 12G 实战 checklist

**数据**：① 先抽 100 条人工误差分析、建自建评测集再动手；② LLM 打分过滤清洗，宁少勿噪；③ 混 5-20% 通用重放；④ 模板统一用目标模型 chat template，EOS 由模板生成。
**训练**：⑤ 7-14B 用 4-bit QLoRA（7B 约 7-10G）或 ≤4B bf16 LoRA / ≤1B 全参；⑥ r=16、alpha=2r、lr≈1e-4、batch 顶显存+梯度累积；⑦ 先冒烟再全量，产物带实验号。
**评测**：⑧ 自建验证集 × 多 seed 测方差，不信公开基准；⑨ 训练前后各跑一次通用能力集看遗忘。
**部署**：⑩ INT4 量化导出，目标推理栈复测模板与 EOS；⑪ 先试自一致性/多数投票，常比再训一轮便宜。

---

## 8. 2025-2026 前沿论文速览

（每个方向取证据链完整、可直接落地的代表工作；已覆盖主题不重复）

### 8.1 稀疏注意力

| 论文 | arXiv | 核心贡献 |
| --- | --- | --- |
| NSA（DeepSeek） | 2502.11089 | 首个硬件对齐、**原生可端到端训练**的稀疏注意力，64k 全程提速不掉点 |
| MoBA（月之暗面） | 2502.13189 | 块级门控选关注位置，可在全注意力与稀疏间**无缝切换**（对微调最友好） |
| DeepSeek-V3.2 / DSA | 2512.02556 | 轻量 indexer 选 top-k，生产级模型大幅降复杂度 |
| HyScale | 2610.32057 | 指出 DSA 类系统的训练瓶颈在 indexer selection 步 |

小结：稀疏注意力 2025 年完成「训练可行」验证；微调侧最稳的是 MoBA 可切换性；DSA 进训练链路需 top-k kernel 成熟。

### 8.2 优化器与数据效率

| 论文 | arXiv | 核心贡献 |
| --- | --- | --- |
| Muon is Scalable / Moonlight | 2502.16982 | Muon 可开箱用于大模型，**计算效率约为 AdamW 的 2 倍** |
| The Polar Express | 2505.16932 | 最优矩阵极分解多项式替代 Newton-Schulz，Muon 子程序开销下降 |
| 数据选择有独立 scaling 指数（Apple） | 2507.12466 | 小模型代理可预测大数据集选择收益——佐证平台「画像→筛选」路线 |
| DMO：SFT 数据配比优化 | 2508.11953 | 配比建模为优化问题，可直接求解——映射为平台数据配比 Spec 字段 |

### 8.3 蒸馏新进展

| 论文 | arXiv | 核心贡献 |
| --- | --- | --- |
| Qwen3 报告（蒸馏部分） | 2505.09388 | 小模型用旗舰 off-policy 强 logit 蒸馏，显著省算力——logit 蒸馏生产线实用性定论 |
| Asymmetric OPD | 2605.06387 | 修正 on-policy 蒸馏的优势加权梯度缺陷 |
| Order-Only OPD | 2611.02112 | 只蒸馏 token 排序信息，避免学进教师不确定性；只需 top-k 排序，**通信量小，适合远端蒸馏** |
| CoRD | 2611.07959 | 补上 OPD 盲区（教师可达而学生不可达的状态），蒸馏失败常见病有了对症方法 |

主线：从 off-policy SFT 转向 **on-policy + token 级教师反馈**，工程焦点是降 teacher 载荷成本。

### 8.4 PEFT 理论与模型合并

| 论文 | arXiv | 核心贡献 |
| --- | --- | --- |
| LoRA vs Full FT 理论刻画 | 2605.19018 | 何时等价、何时有差距的理论依据——可据此提示「任务复杂度高于 rank 时建议全参」 |
| LoRA-Muon（EleutherAI） | 2606.12921 | Muon 搬到低秩流形，缓解 LoRA 调参敏感 |
| aLoRA（IBM） | 2504.12397 | adapter 只作用于激活，多 adapter 热切换且免重算 KV cache |
| Recycling LoRAs | 2602.12323 | 自适应合并收益真实但被高估，简单方法常打平复杂方法 |
| Output-Space Projection 合并 | 2605.29101 | task arithmetic/soup/TIES/DARE 的统一解释，首个有形式保证的合并框架 |

**merge 当「免费提升」的共识**：同底模多 LoRA 的轻量线性合并值得一试；自适应选择/系数优化收益不稳定，需逐任务验证。

### 8.5 量化

| 论文 | arXiv | 核心贡献 |
| --- | --- | --- |
| BitNet v2 | 2504.18415 | Hadamard 处理激活离群值，1-bit LLM 原生 4-bit 激活 |
| BitNet b1.58 2B4T | 2504.12285 | 首个开源 2B 级原生 1-bit LLM |
| **BitDistill** | 2510.13998 | 把现成全精度 LLM 微调成 1.58-bit，推理显存省 10 倍且任务性能不显著降——**与平台最贴合，可作新任务类型** |
| MXFP4 训练（NVIDIA） | 2502.20586 | 首个近无损 MXFP4 训练配方，GEMM 省 1.6x |
| Quantization Meets Reasoning | 2501.03035 | **低比特对数学推理退化不成比例地大**——量化模型评测必须加推理类基准 |

### 8.6 测试时与推理效率

| 论文 | arXiv | 核心贡献 |
| --- | --- | --- |
| s1 | 2501.19393 | 1K 样本 + budget forcing，32B 超 o1-preview 最高 27% |
| Scaling over Scaling | 2505.20522 | 内部 test-time scaling 有平台期 |
| The Sequential Edge | 2511.02309 | 顺序自修正优于并行采样 |
| G-KV | 2512.00504 | 推理模型长 CoT 的解码期 KV 逐出——**推理模型 serve 配置应与普通对话分开** |
| Early-Exit 退化 | 2603.23701 | 负结果：提前退出收益在退化，暂不投入 |

### 8.7 遗忘与稳定性

| 论文 | arXiv | 核心贡献 |
| --- | --- | --- |
| SelfAug | 2509.03934 | 分布自对齐缓解遗忘，**无需保留旧数据**——适合平台默认正则项 |
| 多语言遗忘条件分析 | 2510.19546 | 何时遗忘会发生（覆盖度/分布/任务相似度）——画像模块可加「遗忘风险预判」 |
| LoRA 持续学习理论 | 2609.39367 | 低秩更新抑制/加剧遗忘的精确刻画 |
| LoRA 保安全对齐 | 2507.17075 | LoRA 微调比全参更能保持安全对齐——**全参微调应触发对齐损失风险提示** |

### 8.8 架构观察位

Kimi Linear（2510.26692，KDA+MLA 混合，全维度超全注意力、KV -75%、1M 上下文吞吐 6x）；MoDA（2603.15619，动态深度注意力，需从头训练）。两者需内核级支持，等生态 kernel 成熟再评估，列入观察名单不投入。

---

## 9. 与本平台的映射（按优先级）

### P0：低成本直接落地（recipe/默认值层）

| 动作 | 依据 |
| --- | --- |
| recipe 默认开 `enable_liger_kernel`、`packing+neat_packing`、FA2、bf16 | §2.3 清单 |
| 默认 `optim: adamw_8bit`（全参场景） | §2.1 |
| LoRA 默认配方更新：**rank=16、lr≈全参 10×、全线性层挂载** | §3.2 Schulman/Raschka 实证 |
| 数据管线默认混 5-20% 通用重放；画像输出「遗忘风险」提示 | §7.4/§8.7 |
| 起跑预检加：chat template + EOS + pad 一致性 | §7.6（社区第一常见翻车点） |
| 评测门禁加：量化后模型跑推理类基准（防单基准误判） | §8.5（2501.03035） |

### P1：模块级增量

| 动作 | 依据 |
| --- | --- |
| 数据配比字段 + DMO 求解器（验证 loss 驱动） | §8.2（2508.11953） |
| LoRA-GA 初始化选项（自实现，PEFT 未内置） | §3.1 |
| YaRN 扩窗 recipe 可选项；基座判据加「GQA/MLA/滑窗友好」 | §4.2/4.3 |
| eval.py 补 best-of-N / 多数投票评测模式；记录长度-准确率曲线 | §6.4 |
| RL 里程碑（GRPO）：TRL 单卡起步，recipe 内置 Dr.GRPO/GSPO/DAPO 开关与 dynamic sampling；num_generations 默认 8 | §5.2-5.4 |
| 部署模板统一：vLLM/SGLang + prefix cache + INT4（12G）+ EAGLE-3/n-gram 投机解码 | §6.1-6.3 |

### P2：里程碑/观察项

| 动作 | 依据 |
| --- | --- |
| Unsloth（M8，含 Faster MoE 结论备案） | §4.1 |
| QAT（TorchAO，走 axolotl/Unsloth 路线评估） | §2.1 |
| torch.compile 实测（default 模式、小模型先行） | §2.1 |
| BitDistill 式「量化微调」新任务类型原型 | §8.5 |
| 稀疏注意力 / Kimi Linear / Muon 优化器插件 | §8.1/8.2/8.8 |
| 不跟进：MoE 微调（12G 不可行）、NVFP4、Ring Attention、提前退出、VeRA/KaSA | §4.1/6.3/8.6/3.1 |

---

## 10. 开放问题

| # | 问题 | 现状 | 去向 |
| --- | --- | --- | --- |
| 1 | Liger × LF 0.9.5 兼容性 | 社区有 liger 0.3.0 报错 issue | 下次引擎升级提交实测（P0 前置） |
| 2 | `torch_compile` 经 HF 继承可用性 | LF 未文档化，未验证 | 引擎升级时按 §2.3 实测 |
| 3 | LoRA-GA 自实现工作量 | PEFT 未内置，需评估实现成本 | P1 排期前做工作量估算 |
| 4 | 12G 卡 GRPO 实际上限 | 社区数据 0.5B-4B 可行、7B 边缘，未本机实测 | RL 里程碑预检标定 |
| 5 | 自托管成本估算 | ¥0.16/h 与云差 1-3 个数量级均为推断 | 首轮真实训练后按电表/计时回填 |
| 6 | 量化模型推理退化幅度 | 论文给方向性结论，未对平台评测集量化 | 评测门禁落地时补 A/B |

---

## 11. 参考来源

### 训练优化

- Liger Kernel: https://github.com/linkedin/Liger-Kernel ｜ 论文: https://arxiv.org/abs/2410.10989
- Apple CCE: https://arxiv.org/abs/2411.09009 ｜ https://github.com/apple/cut-cross-entropy
- Flash Attention: https://github.com/dao-ailab/flash-attention ｜ FA4: https://www.together.ai/blog/flashattention-4 ｜ https://lambda.ai/blog/flashattention-4-gives-the-nvidia-blackwell-platform-its-most-optimized-attention-kernel-yet
- FlexAttention: https://pytorch.org/blog/flexattention ｜ https://arxiv.org/abs/2412.05496
- torch.compile: https://docs.pytorch.org/tutorials/intermediate/torch_compile_full_example.html ｜ torchtune+Liger: https://pytorch.org/blog/peak-performance-minimized-memory ｜ https://github.com/karpathy/build-nanogpt/issues/6
- DeepSeek-V3（FP8）: https://arxiv.org/abs/2412.19437 ｜ Colfax 分析: https://research.colfax-intl.com/deepseek-r1-and-fp8-mixed-precision-training
- Muon/Moonlight: https://arxiv.org/abs/2502.16982 ｜ Kimi K2: https://arxiv.org/abs/2507.20534 ｜ Muon 微调: https://arxiv.org/abs/2605.10468 ｜ https://pytorch.org/blog/using-muon-optimizer-with-deepspeed
- GaLore: https://arxiv.org/abs/2403.03507 ｜ BAdam: https://arxiv.org/abs/2404.02827 ｜ APOLLO: https://arxiv.org/abs/2412.05270 ｜ 8-bit 优化器: https://huggingface.co/docs/bitsandbytes/en/optimizers
- Packing: https://arxiv.org/abs/2107.02027 ｜ 激活检查点: https://pytorch.org/blog/activation-checkpointing-techniques ｜ ZeRO-Offload: https://www.deepspeed.ai/tutorials/zero-offload/
- QAT: https://pytorch.org/blog/quantization-aware-training ｜ https://docs.axolotl.ai/docs/qat.html ｜ https://unsloth.ai/docs/blog/quantization-aware-training-qat
- LLaMA-Factory 参数表: https://llamafactory.readthedocs.io/en/latest/advanced/arguments.html

### PEFT 与架构

- VeRA: https://arxiv.org/abs/2310.11454 ｜ LoRA-GA: https://arxiv.org/abs/2407.05000 ｜ LoRA-Pro: https://arxiv.org/abs/2407.18242 ｜ KaSA: https://arxiv.org/abs/2412.06071 ｜ LoRA-Dash: https://arxiv.org/abs/2409.01035 ｜ SVFT: https://arxiv.org/abs/2405.19597 ｜ MoSLoRA: https://arxiv.org/abs/2406.11909 ｜ HydraLoRA: https://arxiv.org/abs/2404.19245 ｜ MoLE: https://arxiv.org/abs/2404.13628
- Raschka: https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms ｜ https://lightning.ai/blog/lora-insights ｜ LoRA Without Regret（Thinking Machines/Schulman）: https://thinkingmachines.ai/blog/lora
- LoRA Learns Less and Forgets Less: https://arxiv.org/abs/2405.09673 ｜ Illusion of Equivalence: https://arxiv.org/abs/2410.21228
- Qwen3: https://arxiv.org/abs/2505.09388 ｜ Mixtral: https://arxiv.org/abs/2401.04088 ｜ Unsloth Faster MoE: https://unsloth.ai/docs/basics/faster-moe
- GQA: https://arxiv.org/abs/2305.13245 ｜ MLA: https://huggingface.co/blog/NormalUhr/mla-explanation ｜ TransMLA: https://arxiv.org/abs/2502.14837
- Gemma2: https://arxiv.org/abs/2408.00118 ｜ Gemma3: https://arxiv.org/abs/2503.19786 ｜ MiniMax-01: https://arxiv.org/abs/2501.08313 ｜ Jamba: https://arxiv.org/abs/2403.19887 ｜ Zamba: https://arxiv.org/abs/2405.16712
- YaRN: https://arxiv.org/abs/2309.00071 ｜ LongRoPE: https://arxiv.org/abs/2402.13753
- Phi-4: https://arxiv.org/abs/2412.08905 ｜ SmolLM3: https://huggingface.co/blog/smollm3
- 小模型基准: https://www.distillabs.ai/blog/we-benchmarked-12-small-language-models-across-8-tasks-to-find-the-best-base-model-for-fine-tuning ｜ https://oumi.ai/blog/small-fine-tuned-models-are-all-you

### RL 与推理

- verl: https://github.com/verl-project/verl ｜ HybridFlow: https://arxiv.org/abs/2409.19256 ｜ one-step-off: https://verl.readthedocs.io/en/latest/advance/one_step_off.html
- AReaL: https://arxiv.org/abs/2505.24298 ｜ APRIL: https://arxiv.org/abs/2509.18521
- Dr.GRPO: https://arxiv.org/abs/2503.20766 ｜ GSPO: https://arxiv.org/abs/2507.18071 ｜ CISPO/MiniMax-M1: https://arxiv.org/abs/2506.13585 ｜ DAPO: https://arxiv.org/abs/2503.14476 ｜ STEER: https://arxiv.org/abs/2510.10150 ｜ verifier fuzzing: https://arxiv.org/abs/2606.01066
- GRPO+LoRA 工程手册: https://huggingface.co/blog/Weyaxi/engineering-handbook-grpo-lora-with-verl ｜ TRL GRPOTrainer: https://huggingface.co/docs/trl/en/grpo_trainer ｜ ms-swift RL: https://qwen.readthedocs.io/en/v2.5/training/RL/ms_swift.html ｜ NeMo-RL: https://github.com/nvidia-nemo/RL ｜ Modal 指南: https://modal.com/resources/best-compute-rl-fine-tuning-reasoning-models-grpo
- EAGLE-3×vLLM: https://developers.redhat.com/articles/2025/07/01/fly-eagle3-fly-faster-inference-vllm-speculative-decoding ｜ P-EAGLE: https://vllm.ai/blog/2026-03-13-p-eagle ｜ Medusa: https://github.com/FasterDecoding/Medusa
- vLLM prefix caching: https://docs.vllm.ai/en/stable/design/prefix_caching ｜ 社区调优实测: https://www.reddit.com/r/LocalLLaMA/comments/1r61so4/ ｜ vLLM vs SGLang: https://www.spheron.network/blog/vllm-vs-sglang-2026
- NVFP4: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference ｜ 量化格式实测: https://www.beri.net/article/fp8-vs-nvfp4-vs-int4-awq-gguf-quantization-format-accuracy-throughput-2026
- Snell et al.: https://arxiv.org/abs/2408.03314 ｜ s1: https://arxiv.org/abs/2501.19393 ｜ Unsloth GRPO 实测: https://note.com/ngc_shj/n/nadc7d41aa970

### 社区实践

- AIMO 冠军: https://huggingface.co/blog/winning-aimo-progress-prize ｜ NemoSkills: https://arxiv.org/abs/2504.16891 ｜ Marin 8B 复现: https://marin.community/blog/2025/05/19/marin-8b-retro
- Llama 3: https://arxiv.org/abs/2407.21783 ｜ Kimi K2 成本澄清: https://www.yicaiglobal.com/news/kimi-k2-thinkings-reported-usd46-million-training-cost-isnt-official-moonshot-ceo-says
- 评测驱动: https://hamel.dev/blog/posts/evals/index.html ｜ https://eugeneyan.com/writing/evals
- Labonne: https://huggingface.co/blog/mlabonne/sft-llama3 ｜ LLaMA-Factory best practice: https://llamafactory.readthedocs.io/en/latest/advanced/best_practice/index.html
- 数据筛选: AlpaGasus https://arxiv.org/abs/2307.08701 ｜ Nemotron-CC https://arxiv.org/abs/2412.02595 ｜ Dolma https://github.com/allenai/dolma ｜ Persona Hub https://arxiv.org/abs/2406.20094
- SFT 与通用能力（ICLR 2026）: https://openreview.net/forum?id=ru93xpQFi1 ｜ 云定价: https://pricepertoken.com/fine-tuning
- RAG vs 微调共识: https://www.reddit.com/r/LocalLLaMA/comments/1itkgwf/ ｜ 结构化抽取: https://community.databricks.com/t5/technical-blog/end-to-end-structured-extraction-with-llm-part-2-fine-tuning/ba-p/99900
- Unsloth 排障: https://unsloth.ai/docs/basics/inference-and-deployment/troubleshooting-inference

### 前沿论文

- NSA: https://arxiv.org/abs/2502.11089 ｜ MoBA: https://arxiv.org/abs/2502.13189 ｜ DeepSeek-V3.2/DSA: https://arxiv.org/abs/2512.02556 ｜ HyScale: https://arxiv.org/abs/2610.32057
- Polar Express: https://arxiv.org/abs/2505.16932 ｜ AdaMuon: https://arxiv.org/abs/2507.11005 ｜ 数据选择 scaling: https://arxiv.org/abs/2507.12466 ｜ DMO: https://arxiv.org/abs/2508.11953
- Asymmetric OPD: https://arxiv.org/abs/2605.06387 ｜ Order-Only OPD: https://arxiv.org/abs/2611.02112 ｜ CoRD: https://arxiv.org/abs/2611.07959
- LoRA vs Full FT 理论: https://arxiv.org/abs/2605.19018 ｜ LoRA-Muon: https://arxiv.org/abs/2606.12921 ｜ aLoRA: https://arxiv.org/abs/2504.12397 ｜ Recycling LoRAs: https://arxiv.org/abs/2602.12323 ｜ Output-Space Projection: https://arxiv.org/abs/2605.29101
- BitNet v2: https://arxiv.org/abs/2504.18415 ｜ BitNet b1.58 2B4T: https://arxiv.org/abs/2504.12285 ｜ BitDistill: https://arxiv.org/abs/2510.13998 ｜ MXFP4 训练: https://arxiv.org/abs/2502.20586 ｜ Quantization Meets Reasoning: https://arxiv.org/abs/2501.03035
- Scaling over Scaling: https://arxiv.org/abs/2505.20522 ｜ Sequential Edge: https://arxiv.org/abs/2511.02309 ｜ G-KV: https://arxiv.org/abs/2512.00504 ｜ Early-Exit 退化: https://arxiv.org/abs/2603.23701
- SelfAug: https://arxiv.org/abs/2509.03934 ｜ 多语言遗忘条件: https://arxiv.org/abs/2510.19546 ｜ LoRA 持续学习理论: https://arxiv.org/abs/2609.39367 ｜ LoRA 保安全对齐: https://arxiv.org/abs/2507.17075
- Kimi Linear: https://arxiv.org/abs/2510.26692 ｜ MoDA: https://arxiv.org/abs/2603.15619
