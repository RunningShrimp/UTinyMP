# 微调训练流程与算法调研

> 调研日期：2026-11-12。由 5 个并行调研 agent 分头检索并核实（PEFT 算法、对齐与蒸馏算法、Unsloth 框架、端到端工程流程、训练框架生态），本文为综合稿。
>
> 姊妹篇：[efficient-training-research.md](efficient-training-research.md)（第二轮：更快更省资源的效率优化前沿——训练侧优化、PEFT 前沿、高效 RL、推理优化、社区实践与 2025-2026 论文）。
>
> 服务对象：model_train_framework——首版承诺 SFT/LoRA/QLoRA + 单机 NVIDIA（12G 消费卡）+ LLaMA-Factory 0.9.5 引擎；Unsloth 排 M8；平台已有「教师蒸馏」模块（OpenAI 兼容 + Anthropic Messages API 生成训练数据）。
>
> 事实分级：**论文**（arXiv 可溯源）/ **官方**（官方文档、repo、README）/ **经验**（工程实践共识）/ **推断**（估算或分析判断，需实测）。逐份来源清单见 §10。

## 目录

1. [LLM 训练三阶段总览](#1-llm-训练三阶段总览)
2. [微调基础与参数高效微调（PEFT）](#2-微调基础与参数高效微调peft)
3. [后训练对齐算法](#3-后训练对齐算法)
4. [知识蒸馏](#4-知识蒸馏)
5. [端到端工程流程](#5-端到端工程流程)
6. [Unsloth 框架深度调研](#6-unsloth-框架深度调研)
7. [训练框架生态对比](#7-训练框架生态对比)
8. [与本平台的映射](#8-与本平台的映射)
9. [开放问题](#9-开放问题)
10. [参考来源](#10-参考来源)

---

## 1. LLM 训练三阶段总览

| 阶段 | 目标 | 数据形态 | 算法 |
| --- | --- | --- | --- |
| 预训练 | 自监督下一词预测，学语言与世界知识 | 万亿 token 级原始文本，无标注 | next-token CE（平台不做，只做 continued pretraining 场景预留） |
| SFT 指令微调 | 学会「听指令、按对话格式回答」 | 千~百万条（指令, 回答）对，单轮/多轮 | SFT（平台首版） |
| 对齐 | 输出符合人类偏好（helpful/harmless/honest） | 偏好对（chosen/rejected）、奖励标注、或可验证奖励 | RLHF/PPO、DPO 系、GRPO（平台后续里程碑） |

SFT 与预训练的目标函数同构（交叉熵），差别只在数据形态与 loss 范围；对齐阶段才是算法分化的地方（§3）。

---

## 2. 微调基础与参数高效微调（PEFT）

### 2.1 全参微调 vs PEFT

**显存构成**（bf16 + AdamW 混合精度，公开分析一致口径）：

| 组成 | 每参数开销 | 说明 |
| --- | --- | --- |
| 权重 bf16 | 2 B | 前向/反向都要驻留 |
| 梯度 bf16 | 2 B | 全参才有；PEFT 只有 adapter 部分 |
| FP32 主权重副本 | 4 B | 混合精度更新 |
| Adam 状态 m、v（FP32） | 8 B | 全参微调的大头 |
| **合计（全参）** | **≈16 B/参数** | 另加激活值 |
| **合计（LoRA）** | 权重 2 B + adapter 的 16 B | adapter 通常 <1% 参数量 |

公开对比结论：

- LoRA 论文（GPT-3 175B）实测：可训练参数减少 **10,000 倍**、显存降 **3 倍**，质量与全参持平。
- QLoRA 论文实测：65B 16-bit 全参需 **>780 GB**；QLoRA 降至 **<48 GB** 且不损失 16-bit 任务性能。
- QLoRA 论文关键实测：7B 模型 LoRA 权重仅 26 MB，而输入梯度达 567 MB——**LLM 微调的显存瓶颈主要是激活/梯度而非 adapter 本身**，gradient checkpointing 是必要手段。

### 2.2 SFT

- **目标函数**：next-token 交叉熵 `L = -Σ log P(x_t | x_<t)`。
- **Loss masking**：只对 assistant 部分算 loss，prompt 位置 label 置 -100。TRL 官方口径：prompt-completion 数据用 `completion_only_loss`（默认 True）；对话数据用 `assistant_only_loss`（依赖 chat template 的 `{% generation %}` 标记）。QLoRA 论文对有明确 instruction/response 区分的数据「finetune only on the response」。
- **Packing**：多条样本拼接成定长序列提高吞吐；须保证 loss mask 与 attention 边界不跨样本。
- **Chat template**：把 messages 渲染成模型训练时见到的格式（角色标记、特殊 token）；模板不一致是 SFT 失效最常见原因（症状清单见 §5.4）。

### 2.3 LoRA

- **原理**：冻结 W，注入低秩增量 `ΔW = B·A`，B∈R^{d×r}（零初始化）、A∈R^{r×k}（高斯初始化），输出 `Y = XW + (α/r)·X·B·A`。假设：权重更新具有低「内在秩」。
- **参数含义与影响**：

| 参数 | 含义 | 公开结论 |
| --- | --- | --- |
| `r` | 秩，常用 8/16/32/64 | QLoRA 论文消融：r 对性能影响小，**覆盖哪些层才是关键**——全线性层 + LoRA 才追平全参，只挂 q/v 不够 |
| `lora_alpha` | 缩放因子 | 有效缩放是 α/r；常用 α = 2r；调 lr 比调 α 更有效 |
| `lora_dropout` | 正则 | 0.05~0.1 常用 |
| `target_modules` | 挂载层 | 全线性层（q/k/v/o + gate/up/down）优于仅 q/k/v/o（Raschka 实验：加 MLP 投影更接近全参效果） |

- **Merge**：训练后 `W' = W + (α/r)·B·A` 合入基座（`merge_and_unload()`），无额外推理延迟——这是 LoRA 相对 adapter/前缀方法的卖点。注意 merge 是不可逆叠加（见 §5.5 R9 相关说明）。

### 2.4 LoRA 变体

| 变体 | 出处 | 一句话原理与改进点 |
| --- | --- | --- |
| DoRA | arXiv 2402.09353（NVIDIA） | 权重分解为幅度+方向两支，LoRA 只学方向更新；缩小与全参差距，无额外推理开销 |
| rsLoRA | arXiv 2312.03732 | 缩放 α/r 改为 α/√r，稳定高秩训练，使大 rank 可用 |
| LoRA+ | arXiv 2402.12354 | A、B 设不同学习率（固定比值）；涨 1-2%，提速最高约 2 倍 |
| PiSSA | arXiv 2404.02948 | 用 W 的主奇异向量初始化 A、B，冻结残差部分；收敛更快 |
| AdaLoRA | arXiv 2303.10512（ICLR 2023） | 按重要性评分自适应分配秩预算 |
| LoftQ | arXiv 2310.08659 | 量化与 LoRA 初始化联合优化，2-bit 场景收益最大 |

LLaMA-Factory 官方文档确认上述方法均已支持（[tuning_algorithms](https://llamafactory.readthedocs.io/en/latest/advanced/tuning_algorithms.html)）。

### 2.5 QLoRA

- **NF4**：基于分位数量化的 4-bit 数据类型，假设预训练权重零均值正态，取 N(0,1) 的 2^k 个分位数为码本（信息论最优）；实测优于 Int4/FP4（论文 Table 2：PPL 27.41 vs FP4 31.07、Int4 34.34）。
- **双重量化（DQ）**：对量化常数本身再 8-bit 量化，每参数开销 0.5 → 0.127 bit（65B 省约 3 GB），无性能损失。
- **Paged optimizer**：用 NVIDIA unified memory 在显存峰值时把优化器状态换页到 CPU RAM，防长序列 OOM（只在长序列批量时触发，几乎不损速度）。
- **计算路径**：存储 NF4 → 前向/反向逐块反量化为 BF16 → 16-bit 矩阵乘；只对 LoRA 参数算权重梯度。
- **「量化只用于推理是错的」出处**：QLoRA 论文 §1——此前量化方法只在推理可用、训练即失效；QLoRA 首次证明 4-bit 基座 + LoRA 可完全恢复 16-bit 性能（MMLU 均值 53.1 vs BF16 53.0）。注：社区常引的另一句式经查 arXiv v1 全文不存在，引用时以此为准。

### 2.6 量化技术概览

| 方法 | 类型 | 主要场景 | 特点 |
| --- | --- | --- | --- |
| bitsandbytes NF4/Int8 | 训练/推理均可 | **QLoRA 训练**、快速加载 | 无需校准集；LLM.int8 兼容老卡 |
| GPTQ | 训练后、weight-only | **推理部署** 3/4-bit | Hessian 误差补偿；需校准数据 |
| AWQ | 训练后、weight-only | **推理部署**（激活感知） | 依据激活分布保护显著权重 |
| FP8 (E4M3/E5M2) | 权重+激活 | H100+ 原生训练与推理 | W8A8，需 Transformer Engine 等硬件支持 |

口径（HF 官方量化选择指南）：**训练侧量化只有 NF4（QLoRA）与 FP8（新硬件）成熟**；NF4 量化模型不适合直接推理部署，上线前转 GPTQ/AWQ。

### 2.7 显存估算（7B 模型，batch=1 近似）

| 方案 | 公式 | 估算 | 分级 |
| --- | --- | --- | --- |
| 全参 FT（bf16+AdamW） | 7B × 16 B ≈ 112 GB（+激活） | 需 8×A100 级或 ZeRO | 16 B/参数为公开口径；与 QLoRA 论文 65B>780GB 量级一致 |
| LoRA（bf16） | 冻结权重 14 GB + adapter（26 MB 量级）+ 激活 | **约 16–20 GB** | 论文实测 26 MB/567 MB；16 GB 为社区实测口径 |
| QLoRA（NF4+DQ） | 7B × 4.127 bit ≈ 3.6 GB 理论下限；论文实测 4-bit 基座 5.0 GB + adapter + 激活 | **约 6–10 GB** | 基座 5,048 MB 论文实测；总量为推断 |

激活值随 batch×seq_len 线性增长（注意力部分随长度近平方涨）；gradient checkpointing 用约 20~30% 时间换显存。

### 2.8 适用建议

| 场景 | 建议 | 依据 |
| --- | --- | --- |
| 消费级显卡（8–24 GB）+ 7B~13B | QLoRA（NF4+DQ）+ gradient checkpointing + paged optimizer | QLoRA 论文（33B 12h 单张 24 GB 消费卡） |
| 数据量小（千~万级） | LoRA/QLoRA + 全线性层挂载；质量 > 数量（QLoRA 论文：9k OASST1 胜 450k FLAN v2） | QLoRA 论文 |
| 数据量大、追求极限、多卡 | 全参 FT；单机单卡 LoRA 高秩逼近全参 | LoRA/QLoRA 论文 |
| 多任务/多租户服务 | LoRA adapter 热切换；低延迟单任务用 merge | LoRA 论文 |
| 收敛速度/质量上限进阶 | rsLoRA（大 rank）、LoRA+（双 LR）、DoRA | 各论文 |

---

## 3. 后训练对齐算法

### 3.1 RLHF + PPO（InstructGPT 范式）

三步：① SFT 得初始策略；② 偏好对比数据训 Reward Model（Bradley-Terry 损失）；③ PPO 最大化 RM 打分，对冻结的 SFT 副本施加 KL 惩罚防漂移。

**四模型并存问题**：训练时显存同时挂 actor、critic、reward model、reference model，内存约为单模型 3 倍以上（arXiv:2307.04964 实测 RL 阶段内存 >3x）；critic 需与 actor 同步训练、RM 对 OOD 回答易被 exploit，训练不稳定、超参敏感。这是 DPO/GRPO 简化路线的直接动机。

### 3.2 DPO 及变体

**DPO**（arXiv:2305.18290）：RLHF 目标可解析重写成直接分类损失——由 Bradley-Terry 推出**隐式奖励** `r = β·log(π/π_ref)`，无需显式 RM。数据格式：`(prompt, chosen, rejected)`。**省掉** reward model 和 critic，只剩 policy + reference 两模型，稳定如 SFT。

| 变体 | 出处 | 改了什么 | 省了什么 |
| --- | --- | --- | --- |
| IPO | arXiv:2310.12036（DeepMind） | 确定性偏好会过拟合，改平方损失 | 更稳 |
| KTO | arXiv:2402.01306 | 前景理论效用函数替代偏好似然 | **省「成对」数据要求**：只需单边 good/bad 标签；1B–30B 持平或超 DPO |
| ORPO | arXiv:2403.07691 | 偏好惩罚（odds-ratio）并进 SFT 损失，单阶段完成 | 省 ref model + **省掉独立 SFT 阶段** |
| SimPO | arXiv:2405.14734（NeurIPS 2024） | 隐式奖励改长度归一化 + 目标 margin，防长度膨胀 | 省 ref model；不增长回复长度下优于 DPO |
| CPO | arXiv:2401.08417 | 偏好损失叠加 SFT 保底损失 | 省 ref model，更省内存 |

### 3.3 GRPO（DeepSeekMath / DeepSeek-R1）

GRPO（arXiv:2402.03300）：对每个 prompt 采样一组 G 个回答，**组内奖励归一化** `(r − mean)/std` 直接当 advantage，替代 PPO 的 critic。四模型 → 三模型，显存与计算显著下降。

- 代价：每 prompt 要采样多次（推理开销换训练开销）；组内全同分时优势为 0，样本利用率下降。
- DeepSeek-R1（arXiv:2501.12948）用 GRPO 做大规模可验证奖励 RL（数学/代码自动判分），推理行为（反思、长思维链）自发涌现。
- **DAPO**（arXiv:2503.14476，字节）：解耦 clip 上限、动态过滤零优势组、token 级损失、超长惩罚等四项修正，提升稳定性与吞吐。

### 3.4 RLAIF 与宪法 AI（概念）

RLAIF：用 LLM 代替人类给偏好打标（arXiv:2309.00267）；宪法 AI（Anthropic, arXiv:2212.08073）：给模型一组自然语言原则，自我批评、改写生成 AI 偏好数据再做 RLHF。

### 3.5 数据格式硬性要求与选型

| 算法 | 硬性数据要求 | 标注成本 |
| --- | --- | --- |
| SFT | (instruction, response)，单轮/多轮均可 | 低（教师蒸馏可自动生成） |
| DPO/IPO/SimPO/CPO | 偏好三元组 (prompt, chosen, rejected) | 中高（需成对偏好） |
| KTO | 单边 (prompt, response, 好/坏) | 中（无需成对） |
| ORPO | 偏好对，与 SFT 数据同源单阶段 | 中高 |
| RLHF+PPO | 偏好对（训 RM）+ 大量 prompt | 高 |
| GRPO/DAPO | **无需标注答案**，只要 prompt 池 + 可验证奖励（判分器/测试） | 低（但需验证器） |

| 场景 | 推荐路线 |
| --- | --- |
| 数据量小（百~千条高质量） | SFT（LIMA 式精选） |
| 只有单边好/坏标注 | KTO |
| 有偏好对、算力有限 | DPO 或 SimPO |
| 想省掉独立 SFT 阶段 | ORPO |
| 有可验证奖励（数学/代码） | GRPO → DAPO |
| 有强教师 API、想提学生推理 | 教师生成 CoT 数据 + SFT（R1 蒸馏路线，见 §4） |

---

## 4. 知识蒸馏

### 4.1 经典方法

- **Logits 蒸馏**（Hinton, arXiv:1503.02531）：学生拟合教师在温度 T 下软化后的完整 logits 分布（软标签携带类间相似度暗知识），损失 KL(teacher‖student)。LLM 语境即逐 token 的 logits 级蒸馏——**需要教师完整 logits，只能自托管教师**。
- **Sequence-level 蒸馏**（Kim & Rush, arXiv:1606.07947）：用教师生成的输出序列作为学生 SFT 目标——不需要教师 logits，只要生成文本。

### 4.2 LLM 时代的蒸馏实践

| 模式 | 做法 | 与平台的关系 |
| --- | --- | --- |
| 教师生成 SFT 数据（含 CoT） | 教师批量产出「问题→带思维链的回答」，学生直接 SFT | **就是平台现有教师蒸馏模式**。OpenAI 兼容 API 至多提供 top-k logprobs、Anthropic Messages 不提供完整 logits，走 API 只能做 sequence-level（推断，基于两家 API 公开文档） |
| On-policy distillation（Thinking Machines, 2025-10） | 学生自采样轨迹，教师对每个 token 用全词表 logprobs 打分，损失通常 reverse KL；兼得 RL 的 on-policy 探索与逐 token 密集监督 | 需自托管教师；实测 Qwen3-32B→8B 以远低于 RL 的算力达到相当效果 |
| GKD（arXiv:2306.13649，ICLR 2024） | 指出监督蒸馏存在「训练分布 ≠ 学生自生成分布」的 mismatch，在学生自采样序列上蒸馏，可选前向/反向 KL；TRL 有 `GKDTrainer` | 后续里程碑可考虑 |

### 4.3 DeepSeek-R1 蒸馏小模型（公开做法）

用 R1 精选的**约 80 万条**样本（官方口径 "800K samples curated with DeepSeek-R1"）对 Qwen2.5（1.5B/7B/14B/32B）与 Llama3（8B/70B）六个基座做**纯 SFT**（不跑 RL），产出 DeepSeek-R1-Distill 系列。公开结论：

- 小模型只靠 SFT 蒸馏即可大幅获得长链推理能力；
- 蒸馏小模型优于同尺寸直接做 RL 的模型；
- 对蒸馏模型再上 RL 可进一步提升（探索性结果）。

### 4.4 质量 vs 数量

LIMA（arXiv:2305.11206）证明约 1 千条精选样本即可完成有效对齐；R1 的 80 万条是「教师强 + 数据高质量」而非堆量。共识：**多样性 + 教师输出正确性 + 去噪 > 规模**（LIMA、Distilling Step-by-Step）。

---

## 5. 端到端工程流程

### 5.1 流程总览

| 阶段 | 做什么 | 产出 | 常见坑 |
| --- | --- | --- | --- |
| 需求定义 | 明确任务形态、成功判据、非目标 | 任务说明书 + 验收判据 | 目标不可度量；把「通用能力提升」当需求 |
| 数据收集 | 人工编写、业务日志、开源集混合；记录来源与许可 | 原始数据集 + 来源清单 | 单一来源偏置；许可未记录 |
| 清洗/规范化 | 去 HTML/乱码、统一标点全半角、剔 PII | 规范化数据 + 清洗规则清单 | 过度清洗删掉领域特有表达 |
| 去重 | 精确（hash）+ 近似（MinHash/LSH，Jaccard 阈值 0.7~0.8） | 去重后数据 + 重复簇报告 | 只做精确去重，漏掉模板化近似重复 |
| 质量过滤 | 规则（长度/语言/重复率）+ 模型打分（AlpaGasus 式） | 过滤统计 + 被删样本留档 | 阈值一刀切误删关键场景样本 |
| 切分 | **去重之后**再切 train/val/test；test 只读隔离 | 三份分片 + 分片清单 | 先切分后去重造成泄漏 |
| 训练 | 按 recipe 跑 SFT；落命令凭证、loss 曲线、checkpoint | adapter/full 权重 + 训练 CSV + summary | 模板/eos 配错；epochs 过多过拟合 |
| 评测 | 自建垂直评测集 + 与基座 A/B；发布前跑重叠审计 | 评测报告 | 只看 eval loss 或通用 benchmark |
| 迭代 | 按失败 case 归因（数据/超参/模板）定向补数据 | 迭代记录 | 盲目调参不补数据 |
| 发布 | merge → 量化导出 → 服务化，产物带实验 ID | GGUF/HF 权重 + serve 服务 | 合并/量化后未复测 |

### 5.2 数据工程

**格式与 LLaMA-Factory 注册**（官方文档）：

| 格式 | 结构 | 适用 | 备注 |
| --- | --- | --- | --- |
| Alpaca | `instruction / input / output` | 单轮指令 | `input` 可空 |
| ShareGPT | `conversations: [{from, value}, ...]` | 多轮对话 | `dataset_info.json` 需指定 `tags`（role 标签） |
| OpenAI messages | `[{role, content}, ...]` | 通用 | 经 sharegpt 变体映射 |

自定义数据集必须在 `data/dataset_info.json` 注册（`file_name`、`columns` 字段映射、`formatting`、`ranking`、`tags`），训练时按注册名引用。**字段映射错会让样本被静默跳过——生成器应对空数据集 fail-fast。**

**数据量：质量 > 数量**

| 证据 | 结论 |
| --- | --- |
| LIMA（arXiv 2305.11206） | 1000 条精选样本微调 65B，偏好优于 52k 训的 Alpaca |
| AlpaGasus | GPT-4 给 52k 打分筛到约 9k，效果更好 |
| Long Is More（arXiv 2402.04833） | 只取 Alpaca 最长 1000 条即逼近 LIMA |
| 经验 | 垂直任务几百~几万条；<1k 靠高质量人工编写，1w+ 才上模型过滤流水线 |

平台启示：数据管线应产出「质量统计」（条数、长度分布、过滤比例）而非只产出数据本身——对应 `reports/data_quality.json`。

**train/eval 泄漏**：切分必须在去重之后；逐字重叠审计（train ∩ eval = 0）为发布前必跑项。与平台红线 R2 一致。

### 5.3 超参数实践

| 参数 | 推荐值 | 级别与出处 |
| --- | --- | --- |
| lr（LoRA/QLoRA） | 1e-4 ~ 2e-4（QLoRA 可取 2e-4） | 官方（Unsloth 指南、Raschka）；LoRA 有效 lr 约为全参 10 倍 |
| lr（全参） | 1e-5 ~ 2e-5，模型越大越小 | 官方 + 经验 |
| scheduler | cosine；warmup_ratio 0.03~0.1（LLaMA-Factory 示例 0.1） | 官方文档 |
| epochs | 1~3；小数据可多，出现过拟合即停；过多 → 记忆化、泛化差 | 官方（Unsloth）+ 经验 |
| batch size | 显存优先给 per_device_bs，不够用 grad_accum 凑；SFT 等效 16~64 常见 | 经验 |
| cutoff_len | 覆盖样本 p95 长度即可；越长显存近平方涨；OOM 首选降它 | 官方 FAQ #4614 |

**bf16 vs fp16**：fp16 指数 5 位，梯度超 65504 即 Inf/NaN，需动态 loss scaler；bf16 指数位同 fp32，几乎不溢出、免 scaler。RTX 40 系（Ada）bf16 吞吐与 fp16 相同——**12G 卡直接用 bf16**；RTX 20/30 系老卡 bf16 无硬件加速时才退回 fp16 + scaler（推断）。

### 5.4 训练监控与诊断

| 信号 | 形态 | 判读 |
| --- | --- | --- |
| 正常 | train loss 平滑下降，后半段放缓趋平 | 继续训练到 scheduler 走完 |
| lr 过大 | 前期骤降后反弹震荡，或 loss 变 NaN | 降 lr / 检查 fp16 |
| 过拟合 | train loss 继续降、eval loss 回升拐点 | 减 epochs、早停、补数据 |
| 欠拟合 | train/eval 都停高位 | 加数据、加 rank/epochs、查数据格式是否被静默跳过 |
| grad norm | 偶发尖峰后回落可容忍；持续 >10 倍基线且 loss 飙升即爆炸 | 降 lr、开 grad clip（默认 1.0） |
| eval loss vs 真实效果 | eval loss 最低的 checkpoint 未必生成质量最好 | LLaMA-Factory 官方 FAQ 明确：eval loss 低 ≠ 效果好；以垂直评测集为准 |

**chat template / eos 配错的典型症状**（社区 case 汇总）：

| 症状 | 根因 |
| --- | --- |
| 生成停不下来、一直续写 | 模板未在 assistant 末尾追加 eos；或训练 eos ≠ generation_config 的 eos（如 Llama 3 的 `<|eot_id|>` vs `<|end_of_text|>`） |
| 输出中模板标记变成乱码/逐字输出 | 特殊 token 被当普通文本切分 |
| 训练正常、推理早停 | `pad_token` 设成了 `eos_token`，padding 位教坏 eos |
| 微调后 instruct 能力明显退化 | 轻微模板错配在已对齐模型上放大 |

生成器应把「模板 + eos 校验」做成起跑预检项——对应平台预检退 10。

### 5.5 断点续训与 checkpoint 管理

- `save_steps` 常取 100~500（视总步数）；每 checkpoint 含 model + optimizer + scheduler 状态。
- `resume_from_checkpoint` 要求 checkpoint 完整（含 optimizer state）；LoRA checkpoint 只有 adapter 权重时，须先重新挂 base + adapter 再 resume，否则状态错位（transformers issue #29607）。
- adapter-only 产物小（MB 级）、可多 adapter 共存一个基座；full checkpoint 大（GB 级）。平台默认只留 adapter + 基座引用。
- **R9（LoRA rank 变更先 merge）的依据**：merge 是不可逆叠加（W' = W + BA），merge 后再起新 adapter 等于在已偏移基座上训练，历史 adapter 无法对齐——先 merge 旧 adapter 产出完整权重快照、再以新基座开新实验，产物目录隔离。

### 5.6 评测

| 方式 | 适用 | 局限 |
| --- | --- | --- |
| eval loss | 训练中监控 | 与生成质量脱节；受数据分布影响大 |
| 通用 benchmark（MMLU/C-Eval） | 检查通用能力是否退化 | 不反映垂直任务效果；可能与训练数据污染重叠 |
| 自建垂直评测集 + 规则指标（准确率/F1） | 结构化任务 | 需人工建集，覆盖不全 |
| LLM-as-judge | 开放式生成 | MT-Bench（arXiv 2306.05685）确认三类偏差：**位置偏差**（需交换顺序双评）、**冗长偏差**（偏爱更长回答）、**自偏好**（judge 与被评模型不要同源，arXiv 2410.21819） |

基座 vs 微调 A/B：同一评测集、同一模板与采样参数下，基座 / LoRA 未 merge / merge 后 / 量化后各跑一遍，输出逐 case 对照表；**merge→量化后必须复测**（经验）。

### 5.7 单机显存技术栈

| 技术 | 一句话 | 适用 |
| --- | --- | --- |
| DDP | 数据并行、每卡完整副本 | 多卡且单卡放得下 |
| ZeRO-1/2/3 | 分别切分优化器状态 / +梯度 / +参数，通信成本递增 | 单机多卡放不下全参 |
| FSDP | PyTorch 原生 ZeRO-3 | 同上，原生栈优先 |
| 单卡 | sharding 无意义，靠梯度累积 + gradient checkpointing + 量化训练 | **本项目** |
| gradient checkpointing | 重算换激活显存，约慢 20~30%；unsloth 模式进一步省显存并加速 | 12G 卡必开 |
| flash attention | 注意力激活 O(n)，长序列收益大 | Ampere+ 开 |
| QLoRA（4bit bnb） | 冻结基座量化 4bit，只训 adapter | 7B 在 12G 卡的唯一现实路径 |

**12G 卡能力（推断，需实测标定）**：

| 模型 | LoRA (bf16) | QLoRA 4bit | 全参 |
| --- | --- | --- | --- |
| 0.5B | 可行（≤2~3G） | 可行 | 勉强可行（短序列） |
| 1.5B | 可行（约 4~6G） | 可行 | 基本不可行（Adam 状态约 24G） |
| 7B | 不可行（权重 14G 超卡） | 可行（约 10~11.5G，bs=1 + checkpointing；参考 7B QLoRA 实测 11181 MiB） | 不可行 |

### 5.8 发布链路

LoRA merge 回基座（bf16 完整权重）→ 两条路线：

- **GPU 高吞吐**：vLLM 加载 merge 后 HF 权重（PagedAttention + continuous batching）；vLLM 对 GGUF 支持仍是实验性（官方文档），不要把 GGUF 喂给 vLLM。
- **CPU/边缘**：`convert_hf_to_gguf.py` 转 GGUF + `llama-quantize` 出 Q4_K_M 等量化档，llama.cpp/Ollama 运行。

量化后必须复测（§5.6 A/B），确认无模板退化再发布；产物带实验 ID 入 `artifacts/exports/`。

---

## 6. Unsloth 框架深度调研

### 6.1 定位与实现模式

Unsloth（`unslothai/unsloth`）是**开源 LLM 训练加速库**，不是训练框架：不定义训练循环，而是在 `FastLanguageModel.from_pretrained()` 加载时对 HF transformers 的 forward 做 **monkey-patch**，把手写 Triton kernel 注入前向/反向。训练入口仍是 TRL 的 Trainer（SFT/DPO/GRPO 等），与 `TrainingArguments` 完全兼容。即：**Trainer 生态不动，只加速执行层**。

### 6.2 加速与省显存机制

| 机制 | 原理一句话 | 收益（官方宣称） |
| --- | --- | --- |
| 手写 Triton kernel | 替换 RMSNorm、RoPE（变长合并 Q/K kernel）、MLP/SwiGLU、交叉熵等算子，fp16/bf16 手写反传 | 基础 ~2x 的来源；2025-12 加 packing + padding-free 后 3x、省 30% VRAM |
| Flash Attention 2 / SDPA | 注意力本体不自研，沿用 HF FA2/SDPA；官方基准以 HF+FA2 为基线 | — |
| Unsloth Gradient Checkpointing | `use_gradient_checkpointing="unsloth"`：智能重算 + 中间激活 offload 到系统 RAM，开销极小 | 长上下文 4x；70B 上下文 13x |
| Offloaded checkpointing | `"unsloth_offloaded"`：更激进 offload，再省显存但更慢（官方无定量对比页，已查无） | 定性：更省更慢 |
| 8-bit Adam / paged optimizer | 经 bitsandbytes，与 HF 生态同口径 | 非 Unsloth 独有收益 |
| 动态 4-bit 量化 | BnB 4-bit 基础上按模型人工挑敏感层保 16-bit | 多用 <10% VRAM，精度显著更好 |
| Cut/Fused Cross Entropy | fork 自 Apple 的 Cut Cross Entropy，分块流式算 loss 不物化完整 logits | 自研 CE：降 60% VRAM、3.2x 长上下文 |
| MoE 专用 kernel | MoE 路由/专家计算 Triton 化 | MoE 12x、省 35% VRAM（官方 discussion #4020） |

### 6.3 实测数据

**官方基准**（QLoRA rank32、Alpaca、bs2×ga4，基线 HF+FA2）：

- Llama 3.1 8B / 3.3 70B：**2x 速度，>70%/75% 显存下降**（README 总口径："2× faster with 70% less VRAM"）。
- 长上下文：Llama 3.1 8B 在 16GB 卡训 40,724 tokens vs HF 2,551（~16x）；70B 在 A100 80GB 89,389 vs 6,916（~13x）；8GB 卡 HF 直接 OOM。

**第三方**（MarkTechPost 2026-07 横向对比）：主流倍数多为官方数字转述；独立测算 GLM-4.7-Flash 在 RTX PRO 6000 上 **2.1x**、Qwen3 MoE H100 最高 1.77x——**非 Llama 稠密模型收益普遍低于 2x**。LLaMA-Factory 官方 changelog 称其 `use_unsloth` 路径 ~170% 相对加速。独立复现少，引用时标「官方宣称」。

### 6.4 支持范围

- **模型**：Llama 3.x、Qwen2.5/Qwen3/Qwen3.5、Gemma 3、Mistral/Mixtral、Phi-4、DeepSeek V3/R1、gpt-oss、GLM、Granite；vision：Llama 3.2 Vision、Qwen2.5-VL/Qwen3-VL、Gemma 3 多模态。新模型常发布日或数日内跟进，但**逐模型手工适配，滞后于 HF 原生支持**。
- **方法**：SFT（LoRA/QLoRA/full）、continued pretraining、GRPO/DPO/ORPO/KTO（走 TRL 对应 Trainer）、vision SFT、FP8。
- **多卡**：早期 Pro 独占，**现已并入开源库**，经 Accelerate/DeepSpeed 走 DDP/FSDP，但配置手动、官方自标注「重要改进待做」。
- **OS 与硬件（对本平台关键）**：pip 包 `unsloth` 面向 **Linux/WSL + CUDA**。**macOS 官方路径只有 Desktop/Studio 应用（MLX/GGUF），pip 包与 MPS 后端零支持——Triton kernel 不能跑在 MPS 上**。结论：**本机 M4 MPS 冒烟不能走 Unsloth，只能继续 LLaMA-Factory 原生路径**；Unsloth 只进 Linux 训练镜像。

### 6.5 与 LLaMA-Factory 的关系

LLaMA-Factory **内置 Unsloth 后端开关**：`use_unsloth: true` + `use_unsloth_gc`（官方 arguments 文档）。两者不是竞品而是可叠加：LF 是「配方 + 多引擎编排」的完整框架，Unsloth 是「执行层加速库」（LF 内部 import unsloth patch）。直接用 Unsloth = 更极致单卡吞吐与长上下文；用 LF 的开关 = 改动最小，但受 LF 对该开关的适配范围限制（主要 LoRA 类、单卡）。

### 6.6 集成方式

```bash
# Linux（推荐 uv）；main 分支先装 unsloth_zoo 再装 unsloth
uv pip install unsloth --torch-backend=auto
pip install --upgrade --force-reinstall --no-deps unsloth unsloth_zoo
```

```python
from unsloth import FastLanguageModel            # 多模态用 FastModel
model, tok = FastLanguageModel.from_pretrained(
    "Qwen/Qwen2.5-0.5B", max_seq_length=2048, load_in_4bit=True)  # 加载即 patch
model = FastLanguageModel.get_peft_model(model, r=32, target_modules=[...])
# 之后直接用 TRL SFTTrainer + TrainingArguments，训练循环与纯 HF 相同
```

与纯 transformers+PEFT 的 diff 只有三处：入口换成 `FastLanguageModel.from_pretrained`（多 `max_seq_length`/`load_in_4bit`）；`get_peft_model` 来自 unsloth；`use_gradient_checkpointing="unsloth"`。

### 6.7 许可证

双许可：**核心库 Apache-2.0，Unsloth Studio UI 为 AGPL-3.0**。把 `unsloth` pip 包钉进训练镜像无许可障碍；不要把 Studio UI 打进镜像。

### 6.8 限制与坑

1. **单卡路径最成熟**：多卡要手动配 Accelerate/DeepSpeed——与平台「GPU 训练独占串行」（`core/locks.py`）约束天然吻合。
2. **版本脆弱**：deep patch 依赖 transformers/torch 内部实现，torch 过新直接报 `Torch = {v} too new!`，升级需 pin 三方版本组合。
3. **硬件限定 CUDA**：无 MPS/CPU 训练。
4. **模型覆盖逐个手工适配**：能力声明必须带「模型×版本」粒度校验。
5. **debug 难度**：patch 后栈不透明，报错常指向 unsloth 内部；对照实验需关 patch 跑基线。

---

## 7. 训练框架生态对比

（star 数均为 2026-11-12 从 GitHub 读出的约值）

### 7.1 分项目要点

- **LLaMA-Factory**（hiyouga/LlamaFactory，约 76k，Apache-2.0）：`llamafactory-cli train <yaml>` 单文件 recipe 驱动；`data/dataset_info.json` 注册表机制；方法广（预训练/SFT/DPO/KTO/ORPO/SimPO/GRPO；LoRA/QLoRA/DoRA/GaLore 等）；backend 可切 transformers/unsloth/liger/ktransformers/megatron；DeepSpeed/FSDP 多卡 + WebUI。当前 0.9.5（2026-05-30），2~3 月一版，v0.9.4 起仓库更名 LlamaFactory、弃 Python 3.9/3.10。
- **Unsloth**（约 79k）：见 §6。核心库 Apache-2.0，Studio UI AGPL-3.0。
- **HF 官方栈**：transformers Trainer（基座）+ **TRL**（约 19.7k；SFT/DPO/GRPO/KTO/Reward trainer 集；GRPOTrainer 于 v0.14.0、2025-01 加入，成为 RLVR 复现标配，HF Open-R1 基于它）+ **PEFT**（约 21.9k）+ **accelerate**（约 9.9k）+ **bitsandbytes**（约 8.5k，MIT；QLoRA 事实标准）。
- **Axolotl**（约 12.7k，Apache-2.0）：单 YAML 贯穿数据→训练→评估→量化→推理；偏专家向（QAT/PRM/稀疏化、多节点 N-D 并行）；无官方 WebUI。
- **torchtune**（meta-pytorch，约 5.8k，BSD-3）：recipe = 可读可改的训练脚本，PyTorch 原生组合性。**README 明示 2025 年收尾停更（issue #2883），选型排除。**
- **ms-swift**（ModelScope，约 16.1k，Apache-2.0，AAAI 2025）：方法面最宽（LoRA 家族十余种、GRPO 家族最全：DAPO/GSPO/CISPO 等）；宣称 600+ 文本 LLM、300+ 多模态；`swift sft/rlhf` CLI 参数式；默认 ModelScope 下载——**与平台现有 ModelScope 拉取通路契合**。当前 v4.x（2026-03 大版本重构）。
- 其他：XTuner（约 5.2k）已转型超大规模 MoE 的 V1 引擎、暂无 LoRA/QLoRA，与平台定位渐远；Kiln（约 5.3k）是数据合成/评测工作台非训练引擎；W&B weft 已查无官方项目（W&B 有 Weave 观测产品，经回调与各框架集成）。

### 7.2 对比表

| 维度 | LLaMA-Factory | Unsloth | HF TRL | Axolotl | torchtune | ms-swift |
| --- | --- | --- | --- | --- | --- | --- |
| 方法覆盖 | SFT/LoRA/QLoRA/DPO/GRPO/KTO/ORPO/SimPO/多模态 | LoRA/QLoRA/GRPO/DPO | SFT/DPO/GRPO/KTO 等（最细粒度原语） | 全主流 + QAT/PRM/多模态 | SFT/DPO/PPO/GRPO/蒸馏/QAT | 最宽：GRPO 全家族、Agent 训练 |
| RLVR | GRPO（经 TRL/vLLM） | GRPO | GRPOTrainer + 自定义奖励函数（RLVR 事实标准） | GRPO/GDPO | GRPO | DAPO/GSPO 等最全 |
| 引擎后端 | transformers/unsloth/liger/ktransformers/megatron | 自身内核（patch 层） | transformers + PEFT/bnb/unsloth | PyTorch/DeepSpeed/FSDP2/liger | 原生 PyTorch | transformers + Megatron-SWIFT |
| 多卡 | DeepSpeed/FSDP/Megatron | 主要单卡/少卡 | DDP/ZeRO/FSDP（随 accelerate） | 多卡多节点/N-D 并行 | 1–8 卡 | Megatron 全套并行，MoE 强 |
| 易用性 | yaml 一把梭 + WebUI，最低门槛 | notebook/UI 驱动 | Python API + YAML CLI | 单 YAML 全流程，偏专家 | recipe 脚本 + YAML | CLI 参数式，文档中文友好 |
| 社区活跃 | 极高（约 76k，2–3 月一版） | 极高（约 79k） | 高（约 19.7k，v1.0） | 中高（约 12.7k） | **已停更** | 高（约 16.1k，v4.x） |
| 许可证 | Apache-2.0 | 核心 Apache-2.0，Studio AGPL-3.0 | Apache-2.0 | Apache-2.0 | BSD-3-Clause | Apache-2.0 |
| 平台化适配度 | **高**：单 yaml recipe 即模板产物；dataset_info.json 可按数据版本生成；版本钉死容易 | 中：需生成 Python 脚本 | 中高：YAML/Python 双模，适合细粒度 adapter | 高（单 YAML）但配置面大、验证成本高 | 低（停更） | 高：CLI 参数可模板化，ModelScope 通路现成 |

---

## 8. 与本平台的映射

### 8.1 首版（SFT/LoRA/QLoRA、单机）为什么 LLaMA-Factory

1. yaml recipe 与平台「Spec 编译 → 模板渲染 → 独立工程」链路同构：`recipes/llamafactory_sft.yaml` + `train/train.py`（拼 argv 起子进程）正好对上 G1–G5 独立运行契约。
2. `dataset_info.json` 注册表可与平台数据版本快照（`datasets/processed/vNNN` + `dataset.yaml`）机械对接：生成器按版本写注册条目。
3. 版本钉死容易（镜像内 0.9.5），更新节奏 2~3 月一版可预期。
4. 方法广度覆盖后续路线（DPO/GRPO 不必换引擎）；Apache-2.0 无传染风险。

### 8.2 教师蒸馏的定位

平台现有教师蒸馏（OpenAI 兼容 + Anthropic API）= **sequence-level 数据蒸馏**（§4.2 第一行），天然产出 SFT 数据，直接支撑首版。后续路径：

- 最短路径是 **DPO**：教师对同一 prompt 采两个回答 + LLM 判优即可合成偏好对（无需人工标注）。
- GRPO 工程量最大：需要可验证奖励器（判分器/代码测试）与在线采样基建。
- logits 级 / on-policy 蒸馏（GKD）：需自托管教师，平台走 API 的形态做不了。

### 8.3 Unsloth（M8）接入建议

按 §3.3 插件契约接入（新增 adapter + 能力声明 + 契约测试，不改 core）：

1. **最快路径（推荐先做）**：不新建 adapter，在 llamafactory adapter 能力声明与 recipe 生成里透传 `use_unsloth_gc`，新增 Spec 字段 `training.accel_backend: "unsloth"`（映射 `use_unsloth: true`）。零新依赖进平台本体（unsloth 只进训练镜像）。
2. **独立 adapter（M8 主体）**：`adapters/unsloth/`，模板产出 `train/unsloth_train.py`（FastLanguageModel + TRL Trainer）；钉死 `unsloth / unsloth_zoo / torch / transformers` 版本组合进镜像（G4），digest 可入 `runtime.image_digest`。
3. **Spec 新增字段**：`backend: llamafactory|unsloth`；`quantization: "dynamic_4bit"`；`gradient_checkpointing: "unsloth"|"unsloth_offloaded"|"standard"`；`max_seq_length` 顶层化（Unsloth 需加载期指定）。
4. **能力声明扩展**：`backend=unsloth` 时约束 `device=cuda`、`parallel=single`、`os=linux`；**本机 macOS 冒烟必须走 llamafactory 路径**——把「unsloth 不可 MPS」写进能力声明，避免选型器在本机选错。
5. **验证方式**：训练镜像加 unsloth，跑 Qwen2.5-0.5B 10 步冒烟（LF 基线 vs LF+use_unsloth vs 直连 unsloth），比对 tokens/s、峰值 VRAM、loss 一致性；实测数字写回 §1.1。

### 8.4 对平台各模块的具体启示

| 平台位置 | 启示 | 来源章节 |
| --- | --- | --- |
| 数据管线 build_data.py | 去重（精确+MinHash）在切分**之前**；产出质量统计报告；过滤规则与被删样本留档 | §5.1/5.2 |
| 起跑预检 | 模板 + eos + pad 一致性校验；数据集非空（防 dataset_info 映射错静默跳过） | §5.2/5.4 |
| 显存预检/选型 | 按 §2.7 公式实现估算器（全参 16 B/参数；QLoRA 4.127 bit + 激活）；12G 卡 7B 只能 QLoRA | §2.7/5.7 |
| 默认值 | QLoRA `target_modules`=全线性层；LoRA lr 1e-4~2e-4；cutoff_len 取样本 p95；bf16 | §5.3 |
| eval.py | 垂直评测集 + 基座 A/B；LLM-as-judge 需交换顺序双评且 judge 不同源 | §5.6 |
| 红线 R2/R9 | 重叠审计 fail-closed 已有；merge 后新实验以新基座开新目录，已印证 | §5.5 |
| 发布 | merge → 量化 → **复测** → 带实验 ID 入 artifacts/exports；GGUF 不进 vLLM | §5.8 |
| M8 | 按 §8.3 两步接入；Studio UI（AGPL）不进镜像 | §6.7/8.3 |

---

## 9. 开放问题

| # | 问题 | 现状 | 去向 |
| --- | --- | --- | --- |
| 1 | 12G 卡各规模显存数字 | 均为推断/第三方单例，未在本机实测 | 首轮真实训练时按 §5.7 标定，写回 §1.1 |
| 2 | Unsloth 实测收益 | 官方宣称 2x/70%，第三方少 | M8 冒烟实测（§8.3 验证方式） |
| 3 | LLaMA-Factory `use_unsloth` 开关的适配范围 | 文档只说主要 LoRA 类单卡 | M8 实测确认支持矩阵 |
| 4 | ms-swift v4.x 契约 | 大版本重构，未调研迁移面 | 接入前按 §7 选型再评估 |
| 5 | DPO 偏好对合成质量 | 教师自判优的偏差未量化 | DPO 里程碑 spec 里补判优一致性实验 |

---

## 10. 参考来源

### 算法论文

- LoRA: https://arxiv.org/abs/2106.09685
- QLoRA: https://arxiv.org/abs/2305.14314
- DoRA: https://arxiv.org/abs/2402.09353 ｜ rsLoRA: https://arxiv.org/abs/2312.03732 ｜ LoRA+: https://arxiv.org/abs/2402.12354 ｜ PiSSA: https://arxiv.org/abs/2404.02948 ｜ AdaLoRA: https://arxiv.org/abs/2303.10512 ｜ LoftQ: https://arxiv.org/abs/2310.08659
- InstructGPT/RLHF: https://arxiv.org/abs/2203.02155 ｜ RLHF 四模型: https://arxiv.org/abs/2307.04964
- DPO: https://arxiv.org/abs/2305.18290 ｜ IPO: https://arxiv.org/abs/2310.12036 ｜ KTO: https://arxiv.org/abs/2402.01306 ｜ ORPO: https://arxiv.org/abs/2403.07691 ｜ SimPO: https://arxiv.org/abs/2405.14734 ｜ CPO: https://arxiv.org/abs/2401.08417
- DeepSeekMath/GRPO: https://arxiv.org/abs/2402.03300 ｜ DeepSeek-R1: https://arxiv.org/abs/2501.12948 ｜ DAPO: https://arxiv.org/abs/2503.14476 ｜ R1-Distill 模型卡: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
- RLAIF: https://arxiv.org/abs/2309.00267 ｜ 宪法 AI: https://arxiv.org/abs/2212.08073
- Hinton KD: https://arxiv.org/abs/1503.02531 ｜ SeqKD: https://arxiv.org/abs/1606.07947 ｜ GKD: https://arxiv.org/abs/2306.13649 ｜ On-Policy Distillation: https://thinkingmachines.ai/blog/on-policy-distillation
- LIMA: https://arxiv.org/abs/2305.11206 ｜ Long Is More: https://arxiv.org/abs/2402.04833 ｜ MT-Bench: https://arxiv.org/abs/2306.05685 ｜ judge 自偏好: https://arxiv.org/abs/2410.21819
- LlamaFactory 论文: https://arxiv.org/abs/2403.13372 ｜ ms-swift 论文: https://arxiv.org/abs/2408.05517

### 官方文档

- PEFT LoRA: https://huggingface.co/docs/peft/en/package_reference/lora
- TRL SFTTrainer: https://huggingface.co/docs/trl/en/sft_trainer ｜ GKDTrainer: https://huggingface.co/docs/trl/en/gkd_trainer
- HF 量化选择指南: https://huggingface.co/docs/transformers/en/quantization/selecting
- accelerate FSDP/DeepSpeed: https://huggingface.co/docs/accelerate/en/concept_guides/fsdp_and_deepspeed
- LLaMA-Factory: https://github.com/hiyouga/LlamaFactory ｜ tuning_algorithms: https://llamafactory.readthedocs.io/en/latest/advanced/tuning_algorithms.html ｜ data_preparation: https://llamafactory.readthedocs.io/zh-cn/latest/getting_started/data_preparation.html ｜ arguments: https://llamafactory.readthedocs.io/en/latest/advanced/arguments.html ｜ merge_lora: https://llamafactory.readthedocs.io/en/latest/getting_started/merge_lora.html ｜ FAQ #4614: https://github.com/hiyouga/LlamaFactory/issues/4614
- Unsloth: https://github.com/unslothai/unsloth ｜ benchmarks: https://unsloth.ai/docs/basics/unsloth-benchmarks ｜ dynamic-4bit: https://unsloth.ai/blog/dynamic-4bit ｜ long-context: https://unsloth.ai/blog/long-context ｜ 500K 上下文: https://unsloth.ai/docs/blog/500k-context-length-fine-tuning ｜ packing 3x: https://unsloth.ai/docs/blog/3x-faster-training-packing ｜ pip 安装: https://unsloth.ai/docs/get-started/install/pip-install ｜ mac 安装: https://unsloth.ai/docs/get-started/install/mac ｜ DPO/ORPO/KTO 指南: https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/preference-dpo-orpo-and-kto ｜ LoRA 超参指南: https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide ｜ MoE kernel: https://github.com/unslothai/unsloth/discussions/4020 ｜ Cut Cross Entropy: https://github.com/unslothai/cut-cross-entropy
- vLLM GGUF（实验性）: https://docs.vllm.ai/en/stable/features/quantization/gguf

### 生态与三方

- TRL: https://github.com/huggingface/trl（GRPOTrainer v0.14.0；issue #405）｜ Open-R1 教程: https://huggingface.co/blog/open-r1/mini-r1-contdown-game
- PEFT: https://github.com/huggingface/peft ｜ accelerate: https://github.com/huggingface/accelerate ｜ bitsandbytes: https://github.com/bitsandbytes-foundation/bitsandbytes
- Axolotl: https://github.com/axolotl-ai-cloud/axolotl ｜ ms-swift: https://github.com/modelscope/ms-swift ｜ torchtune（停更）: https://github.com/meta-pytorch/torchtune ｜ XTuner: https://github.com/InternLM/xtuner ｜ Kiln: https://github.com/Kiln-AI/Kiln
- 框架横向对比（MarkTechPost 2026-07）: https://www.marktechpost.com/2026/07/22/unsloth-vs-axolotl-vs-trl-vs-llama-factory-a-fine-tuning-framework-comparison-on-speed-vram-and-multi-gpu
- Raschka LoRA 实践: https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms ｜ Anyscale LoRA vs 全参: https://www.anyscale.com/blog/fine-tuning-llms-lora-or-full-parameter-an-in-depth-analysis-with-llama-2
- 混合精度: https://mbrenndoerfer.com/writing/mixed-precision-training-fp16-bf16-loss-scaling ｜ MinHash 去重: https://mbrenndoerfer.com/writing/minhash-algorithm-jaccard-similarity-lsh-deduplication
- eos/pad 坑: https://github.com/huggingface/trl/issues/696 ｜ resume LoRA checkpoint: https://github.com/huggingface/transformers/issues/29607
- 7B QLoRA 12G 实测: https://gist.github.com/Birch-san/57878c4a27cf34f57d3e861865a7d0a2 ｜ VRAM 估算: https://modal.com/blog/how-much-vram-need-fine-tuning
- 偏好算法对比解读: https://argilla.io/blog/mantisnlp-rlhf-part-11
