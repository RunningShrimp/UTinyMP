明白了。这样定位就清楚了。

你要做的不是重新开发一个模型训练框架，也不是重新实现 LLaMA-Factory、Unsloth 的训练算法，而是在现有训练工具之上构建一套 AI-Native 的模型训练工程化框架（Agentic Fine-tuning Engineering Platform）。

它的核心是：

> 将 LLaMA-Factory、Unsloth 等训练引擎封装成可编排的执行后端，通过统一的代码 API、配置文件和图形化界面管理整个工作流，再利用 Agent 将数据处理、训练方案设计、配置生成、训练执行、异常诊断和模型评测串联起来。

这个定位比单纯的 GUI 微调工具更有价值。

我建议将产品拆成三个核心部分：

1. Training Framework：统一配置、SDK、插件和训练执行接口。
2. Training Workbench：数据集、模型、实验、训练任务和模型产物的可视化管理。
3. Training Agent：负责理解需求、规划工作流、调用工具、分析结果和迭代训练。

其中，真正需要自己重点研发的是第一层和第三层，而不是底层训练算法。

## 一、先明确竞争边界：现有项目已经做到哪里？

这里有一个重要的市场变化需要注意：不能再把 Unsloth 简单看成一个训练库。

我查阅了目前的官方文档，有几个发现：

| 项目                | 已经提供的能力                               | 你需要补足的部分                   |
| ------------------- | -------------------------------------------- | ---------------------------------- |
| LLaMA-Factory       | WebUI、配置训练、数据准备、训练、评测、导出  | 跨工具统一、Agent 驱动的工程流程   |
| Unsloth             | 训练引擎、Studio、数据可视化工作流、训练监控 | 跨引擎统一项目管理与工作流         |
| NVIDIA NeMo Curator | 大规模数据清洗、过滤、去重和处理             | 与训练任务、Agent 工作流的统一衔接 |
| Distilabel          | 合成数据、LLM 数据生成和反馈管线             | 统一训练工程与实验管理             |
| MLflow              | 实验跟踪、模型注册、Agent 追踪和评估         | 数据到训练的项目级闭环             |

几个值得特别注意的事实：

- LLaMA-Factory 已经有 Training、Evaluation、Chat、Export 四个主要 WebUI 功能。

  LlamaFactory

  

- Unsloth Studio 已经提供 Data Recipes，可以通过节点工作流将 PDF、CSV 等输入转成训练数据，再经过预览和验证执行完整数据构建。

  Unsloth Documentation+1

  

- LLaMA-Factory v1 已经在内部区分 Core 与 Plugin，包括 DataEngine、ModelEngine 和 Trainer 等组件。

  LlamaFactory 文档

  

因此，你的差异化不应该是把训练参数做成表单，而是把分散的训练工具组织成一个可编程、可追踪、可自动化的工程系统。

我会把产品定位进一步收敛为：

Agent-native LLM Fine-tuning Workbench：面向开发者和 AI 工程师的模型微调工程工作台。

它应该同时满足三种使用习惯：

- GUI-first：通过图形界面完成数据管线和训练流程。
- Config-first：通过 YAML 定义项目和工作流。
- Code-first：通过 Python SDK、CLI 和自定义插件进行程序化开发。

三者共享同一套核心配置和执行引擎，而不是各自维护一套实现。

## 二、产品真正应该做的事情：把微调变成一个工程项目

我建议产品不以 Training Job 为最高层级，而以 Training Project 为中心。

一个训练项目至少包含：

```
my-finetuning-project/
│
├── project.yaml
│
├── datasets/
│   ├── source/
│   ├── processed/
│   ├── validated/
│   └── dataset.yaml
│
├── pipelines/
│   ├── data_pipeline.yaml
│   ├── training_pipeline.yaml
│   └── evaluation_pipeline.yaml
│
├── recipes/
│   ├── qlora_sft.yaml
│   └── dpo.yaml
│
├── experiments/
│   ├── exp-001/
│   └── exp-002/
│
├── artifacts/
│   ├── checkpoints/
│   ├── adapters/
│   └── exports/
│
└── reports/
    ├── data_quality.json
    └── evaluation.json
```

这样设计的好处是，用户可以把整个微调项目放进 Git：

- 数据处理规则可以版本化。
- 训练配置可以版本化。
- Agent 生成的修改可以进行 Diff。
- 实验可以追踪对应的数据、模型、代码和配置。
- 团队成员可以复用训练 Recipe。
- 同一个项目既能在 GUI 操作，也能在 CI/CD 中执行。

这才是工程化框架与普通微调 WebUI 的区别。

## 三、数据管线到模型训练的全流程设计

这是整个产品最值得投入的部分。

我建议把整个过程设计为一个可视化 DAG（有向无环图）工作流。每个节点都是一个可独立运行、测试、复用、版本化的任务。

## Fine-tuning Pipeline

1. Data Ingestion

数据导入：本地文件、HF Dataset、S3、数据库、PDF、CSV、JSONL

2. Data Profiling

数据画像：字段分析、格式识别、语言识别、长度分布、Token 统计、质量检测

3. Data Processing

格式转换、清洗、去重、异常样本过滤、数据增强、数据合成

4. Quality Assurance

质量评分、人工标注、抽样审核、数据集划分、Schema 校验

5. Dataset Snapshot

生成不可变数据集版本，记录处理步骤、参数、输入来源和数据哈希

6. Training Planning

Agent 选择模型、训练方法、Backend、Batch Size、学习率和硬件资源

7. Training Execution

LLaMA-Factory

Unsloth

统一启动、日志、指标、Checkpoint 和异常管理

8. Evaluation

自动评测、基础模型对比、测试集验证、模型效果分析

9. Model Packaging

Adapter 合并、模型转换、量化、模型注册和导出

这里有一个非常重要的设计要求：

每一个节点都必须能够单独执行，而不是只有从头到尾运行整条 Pipeline。

例如，数据清洗结束以后，用户修改了训练参数，不应该重新处理数据；训练失败后，也不应该重新执行数据生成流程。

因此，每个节点应当保存：

- 输入参数及输入数据版本。
- 执行环境和依赖版本。
- 输出文件及数据哈希。
- 执行状态和耗时。
- 日志和错误信息。
- 是否可以缓存和复用。

建议底层使用内容寻址的缓存机制，保证输入和处理逻辑完全一致时能够复用结果。

## 四、Agent 应该怎么融入？

我不建议将 Agent 定义成一个聊天机器人，而应该将其视为整个训练工程系统的智能控制层。

它能够理解用户意图，然后根据当前项目状态规划、生成和执行工作流。

### 1. Agent 能力划分

建议采用一个 Supervisor + 专业化 Worker 的结构。

Training Supervisor Agent

理解用户需求、制定计划、分解任务、调用 Worker、审批和协调工作流

Data Agent

数据分析、清洗、转换和增强

Recipe Agent

模型选择、训练方法和配置生成

Training Agent

资源检查、任务启动和异常诊断

Evaluation Agent

评测设计、结果对比和优化建议

Tools / MCP / Plugins

Dataset Inspector · Data Processor · Model Registry · GPU Inspector · Recipe Generator · Trainer Runner · Log Analyzer · Evaluator

Agent 不必全部独立部署成微服务。第一版可以使用一个 LangGraph StateGraph，内部通过不同节点和工具实现这些专业职责。

### 2. Agent 能做什么？

例如，用户对 Agent 说：

> 我有一批客服对话数据，帮我训练一个能够处理电商售后问题的 Qwen 模型，使用 QLoRA，尽量控制显存成本。

Agent 应该完成以下工作：

| 步骤 | Agent 行为   | 产生的结果                    |
| ---- | ------------ | ----------------------------- |
| 1    | 分析需求     | 识别 SFT、QLoRA 任务          |
| 2    | 检查数据     | 识别字段、格式和缺失值        |
| 3    | 分析数据质量 | 发现重复、异常、低质量样本    |
| 4    | 提出处理方案 | 生成数据处理 Pipeline         |
| 5    | 选择模型     | 根据显存和业务需求推荐模型    |
| 6    | 生成 Recipe  | 自动生成训练配置              |
| 7    | Preflight    | 兼容性、Token、显存和环境检查 |
| 8    | 启动训练     | 调用对应 Backend              |
| 9    | 监控训练     | 分析 Loss、显存、异常日志     |
| 10   | 评测模型     | 对比基础模型与微调模型        |
| 11   | 提出建议     | 给出是否需要继续优化的建议    |

最重要的是，这个过程中要有人工审批节点。

例如，数据处理方案可以由 Agent 自动生成，但正式删除数据、调用收费模型进行大规模数据生成、启动高成本 GPU 任务、发布模型，都应该按照项目权限要求审批。

### 3. Agent 不是训练执行器

我认为这一点必须在架构设计阶段明确。

Agent 负责：

- 理解和规划。
- 调用工具。
- 分析数据。
- 生成配置。
- 诊断错误。
- 提出优化方案。

真正执行工作的应该是确定性 Runtime。

例如：

```
Agent:
  "数据存在 12% 的重复样本，建议去重"

       ↓

Pipeline Executor:
  Execute(DeduplicateNode)

       ↓

Dataset Service:
  Create Dataset Version v2

       ↓

Agent:
  Analyze v2 quality report

       ↓

User Approval:
  Approve dataset version

       ↓

Training Runtime:
  Launch QLoRA Job
```

不要允许 Agent 随意拼接 Shell 命令、修改训练环境或者绕过任务状态管理。

技术上可以采用：

- LangGraph：Agent 状态管理、任务规划、审批和恢复。
- MCP：向 Agent 暴露标准化工具。
- Dagster：数据资产、数据管线和血缘管理。
- MLflow：实验记录、模型和数据关联。

LangGraph 支持持久化执行和 Human-in-the-loop，适合长时间运行的 Agent 工作流；Dagster 则适合组织可测试、可追踪的数据管线。

GitHub+2



## 五、配置、代码、GUI 三种模式应该怎样统一？

这是我认为你的产品最值得认真设计的一部分。

不应该分别开发三个入口，然后产生三套完全不同的工作流。

应该采用：

统一 DSL → 统一 Spec → Pipeline Compiler → Runtime。

Code

Python SDK

Config

YAML DSL

Visual

GUI Editor

Canonical Project Spec

统一的类型定义、配置校验、版本管理

Pipeline Compiler

解析、检查依赖、构建执行计划、能力匹配

Unified Runtime

数据执行、训练调度、评测执行

例如：

```
apiVersion: ftflow/v1
kind: TrainingProject

metadata:
  name: ecommerce-customer-service

data:
  source:
    type: jsonl
    path: ./datasets/customer_service.jsonl

  pipeline:
    - type: inspect
    - type: normalize
      format: messages
    - type: deduplicate
    - type: quality_filter
    - type: split
      train: 0.9
      validation: 0.1
    - type: tokenize_preview

model:
  id: Qwen/Qwen3-8B

training:
  task: sft
  method: qlora

  backend:
    strategy: auto
    candidates:
      - llamafactory
      - unsloth

  hyperparameters:
    learning_rate: 0.0001
    epochs: 3
    batch_size: 2

evaluation:
  enabled: true
  compare_with_base: true

agent:
  mode: assisted
  allow:
    - inspect_data
    - generate_config
    - diagnose_training

  require_approval:
    - execute_training
    - publish_model
```

这个配置可以同时被：

- GUI 解析成节点和参数表单。
- Python SDK 加载和修改。
- CLI 执行。
- Agent 读取、生成和修改。
- Git 进行版本管理和 Diff。

建议使用 Pydantic 定义核心 Schema，再生成 JSON Schema 供前端使用。

对于底层 LLaMA-Factory 和 Unsloth 独有的配置，提供 `backend_options` 扩展字段，不要把所有底层参数硬塞进统一协议。

## 六、系统技术架构建议

建议采用控制平面和执行平面分离。

## System Architecture

Frontend / Developer Interface

Project Dashboard

Visual Pipeline Editor

Training Studio

Agent Workspace

Experiment Center

Model Registry

React · React Flow · Monaco Editor

Agent Plane

Agent Orchestrator · Planner · Data Agent · Recipe Agent · Training Agent · Evaluation Agent

LangGraph · MCP · Structured Tool Calling

Control Plane · Python Services

Project Service

Spec & Config

Plugin Registry

Pipeline Compiler

Job Manager

Backend Manager

Dataset Manager

Experiment Manager

Execution Plane

Data Runtime

Polars · DuckDB · PyArrow · NeMo Curator · Distilabel

Training Runtime

LLaMA-Factory Adapter · Unsloth Adapter

Evaluation Runtime

Custom Evaluators · LLM Judge · Benchmark Runner

Environment Runtime

Local Process · Docker · Remote GPU Worker

Infrastructure & Storage

PostgreSQL · MinIO/S3 · MLflow · GPU · Redis

### 技术选择上的几个关键点

| 模块       | 建议                                 |
| ---------- | ------------------------------------ |
| 核心 SDK   | Python                               |
| 配置系统   | Pydantic + JSON Schema + YAML        |
| GUI        | React + React Flow                   |
| Agent      | LangGraph                            |
| 数据处理   | Polars + DuckDB + PyArrow            |
| 数据工作流 | Dagster（或自行实现轻量 DAG Runner） |
| 训练执行   | 独立 Python Worker                   |
| 训练引擎   | LLaMA-Factory + Unsloth              |
| 训练追踪   | MLflow                               |
| 元数据     | PostgreSQL                           |
| 文件和模型 | MinIO / S3                           |
| 环境隔离   | Docker                               |

对于训练任务这样的长时间运行作业，不要让 Agent 进程直接持有训练进程。应通过独立 Worker 启动和管理训练，并通过事件与状态更新向控制平面反馈。

MLflow 已经具备实验、指标、代码版本、数据集和模型之间的追踪能力，可以复用，而不必重做一个实验管理系统。

MLflow AI Platform+2



## 七、建议的 MVP 边界

不要第一版做太大。我建议先做出一个真正可以使用的闭环。

MVP 功能范围

建议优先级

基础能力

- Training Project 管理
- YAML 配置和 Python SDK
- 可视化 DAG 编辑器
- 插件注册与能力声明
- 本地 GPU 环境检测

数据管线

- JSON、JSONL、CSV 导入
- 数据结构自动识别
- Schema 转换和数据清洗
- 去重、异常过滤
- 数据质量报告
- 数据集版本管理

模型训练

- LLaMA-Factory Adapter
- Unsloth Adapter
- SFT、LoRA、QLoRA
- 配置生成和兼容性验证
- 训练日志、Loss、GPU 监控
- Checkpoint 和断点恢复

Agent

- 自然语言生成数据管线
- 数据质量分析
- 自动生成训练配置
- 训练错误诊断
- 自动生成评测报告

模型交付

- 基础模型与微调模型对比
- 模型导出
- 实验记录
- 模型产物管理

第一版先限制为 Linux + NVIDIA 单机 GPU + LLM 的 SFT/LoRA/QLoRA。先把两个 Backend 的基本兼容任务跑通，不急于支持 GRPO、DPO、多节点和所有模型家族。

另外，LLaMA-Factory v1 的官方文档目前将其标注为实验性架构，因此建议最初通过版本固定的 CLI、配置和独立进程适配，不要直接依赖其未稳定的内部实现。

LlamaFactory 文档+1



## 八、我认为最终应该形成的产品形态

这个产品可以看成三个工具的结合：

[Visual Notebooks in Visual Notebooks | C3 AI Documentation](https://images.openai.com/static-rsc-4/oC3RsXcGXS3PqRftUijIvrC2Y-XOLelbFxTSP-Z8c2Pl2qQSL-lFaESlLeKZPtiP4XlviLeZC45rVU3NsGbN09GKnelTE_t8deMnmbZEc7ITW9jRoUkX0F7tS3SqACpThHUmavDflRrJDz9IUWVol7gUzTJ2UN8ozla81EK5hms?purpose=inline)

Data Pipeline Studio

数据管线设计、预览、调试和质量管理

Training Studio

模型选择、训练配置、运行监控和实验比较

[Niebex - Agentic AI & Software Engineering](https://images.openai.com/static-rsc-4/U-F2EL7ZUUN9SJzzPhdUHZ-hixI7oV_ctXgVVQHCArSrnjo5ULTa7ePMUd0IAxUht-dkCMBRiVVlDB-sId_Ocvb-o3u00RK_cc2f4JTdBX4aosVLkkOlBDdMBTfpQNJszDNlaDxFHf7ZKY9PPADJMRyIksoXRWHWx4Pi2XBSHlI?purpose=inline)

Agent Workspace

自然语言驱动工作流、执行审批和错误诊断

[Install the GitHub Copilot Extension | Flightcrew](https://images.openai.com/static-rsc-4/zSAJHYNOzPwR7T5ZIZ276EngEHzU79712ebYzyrKFS98qX_ERohc2uPhH5aKDR_tB-1Bks9ge8nxR0yOFqmpEopifT7hwvf02HYognq7laVnh2kEfCEb6mhS1kvtjvpXTQWtfdjmuWVXKYVcE6z3WBZuyjNkvnfsl82-VKPtPFU?purpose=inline)

Developer Workspace

代码、YAML、CLI、SDK、Git 和自定义插件

这几个部分共享同一个 Training Project，不是互相独立的产品。

我尤其建议把项目设计成 Git-friendly。 用户可以在 GUI 里面搭建数据管线，然后将工作流保存为 YAML；也可以直接在 IDE 中修改配置，再回到 GUI 进行可视化检查。Agent 对配置的任何修改都能形成 Diff，并且可以回退。

最终，我认为这个项目可以形成一个非常明确的定位：

> 一个 Agent-Native、Code-First、Config-Driven 的开源模型微调工程化平台。它整合现有训练引擎，为数据准备、数据质量、训练编排、实验管理和模型交付提供统一的开发体验。

这里真正值得自研的核心资产有四个：

1. 统一训练 DSL 和 SDK：解决不同训练框架的配置与能力差异。
2. Pipeline Runtime：解决数据管线、训练任务和评测任务的统一执行。
3. Agent Orchestration：把模型训练经验和工程操作能力转化成可执行的 Agent。
4. Project / Experiment Lineage：确保整个过程可追踪、可复现、可协作。

这四部分构成了产品真正的技术壁垒，而 LLaMA-Factory 和 Unsloth 则是可替换、可升级的底层执行组件。

