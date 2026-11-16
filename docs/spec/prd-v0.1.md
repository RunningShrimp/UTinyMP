# PRD v0.1 · ftflow（已取代）

> **已被 `prd-v0.2.md` 取代**：本项目是平台，不是单个训练项目。本版保留作对比。

> 通用工程化的 LLM 微调框架：把 LLaMA-Factory / Unsloth 等引擎包成可编排后端，用一份 Canonical Spec 统管数据、训练、评测与交付。
> 本文是 v0.1 的产品需求，以用户故事为主线。技术设计另立文档（下一轮）。

| 项 | 取值 |
| --- | --- |
| 版本 | v0.1 草案 |
| 日期 | 2026-11-03 |
| 负责人 | rs |
| 评审状态 | 待评审 |
| 上游文档 | `docs/temp.md`（产品设想）、`AGENTS.md`（工程约束） |
| 本文范围 | v0.1 的 CLI + Python SDK 形态；GUI 与第二后端只写边界，不展开 |

## 1 定位

给会写 Python 的工程师一个可版本化的微调工程层：数据从原始文件走到不可变版本，配置从 YAML/SDK 走到一次可复现的运行，结果从指标走到可对比的评测报告。底层引擎（LLaMA-Factory / Unsloth）可换，上层的 Spec、目录与命令不变。

一句话验收：**同一份项目，换引擎、换机器，命令不改、目录不改，只有 `backend` 字段不同。**

## 2 问题与边界

### 2.1 今天工程师怎么做

- 清洗脚本、转换脚本、训练命令散在三个地方，参数靠 shell history 和 notebook 找回。
- 换引擎要重写一遍参数映射，配置的语义只存在某个人的脑子里。
- 数据版本靠复制文件夹，实验记录手填，三个月后说不清某次效果对应哪批数据。
- 训练失败要翻几千行日志，OOM、版本不符、数据格式错混在一起。

### 2.2 我们不做什么

- 不做训练算法本身：不重写 attention、不写 kernel、不做分布式框架。
- 不做通用数据标注平台：只处理「已有数据 → 可训练数据集」这段。
- 不做推理服务与线上部署：只导出可加载的 adapter 与合并权重。
- v0.1 不做 GUI、多机多卡、多租户、RBAC、AutoML。

### 2.3 与现有工具的边界

| 工具 | 它强在哪 | 我们补什么 |
| --- | --- | --- |
| LLaMA-Factory | 训练覆盖广，SFT/DPO/ORPO 都有 | 项目级 Spec、数据版本、跨引擎抽象、改动可 diff |
| Unsloth | 单卡快、显存省 | 同上；并作为第二个 adapter 检验抽象 |
| Axolotl | YAML 配置成熟 | 数据管线、项目工作区、评测链路 |
| MLflow | 实验追踪完整 | 复用，不自研指标库 |
| Dagster | 资产血缘与调度 | v0.1 用轻量 DAG，按需再引入 |

## 3 目标与非目标

### 3.1 v0.1 成功标准

1. 只有 CPU 的 Mac 能跑通：JSONL → 清洗 → 数据集 v001 → 0.5B QLoRA 10 步 → 指标落盘 → adapter 导出，全 CLI，退出码 0。
2. 同一项目换到 Linux + NVIDIA 单卡，只改 `training.backend_options`，命令与目录不变，能跑真实 SFT。
3. 数据与训练两步可单独重跑；产物带哈希；重复执行命中缓存。
4. 一份 recipe 能在两个项目间复用，只改数据路径与模型名。
5. 没有 LLM key 时，`ftflow agent data` 降级为确定性规则，仍产出可审阅的策略文件。

### 3.2 非目标（v0.1 不做，做到会写进 v0.2）

- 图形界面、可视化 DAG 编辑、实时曲线。
- Unsloth 后端（v0.2 接入，见 US-ADAPT-002）。
- 多方法串联的实际执行（Spec 预留 `training.steps`，v0.1 只跑一段）。
- 数据合成、付费 API 批量生成。
- LLM Judge 评测、人工评审流。
- 多机、队列、K8s、多租户。

## 4 角色

### 4.1 P1 算法工程师（主角色）

- 画像：3 年经验，写 PyTorch，手上有 1–8 张卡，做过 LoRA，读得懂论文但不写 kernel。
- 目标：一周内把一批业务数据训到能上线评测，并且别人能复现。
- 痛点：脚本不可复现；换引擎重写；数据清洗靠 notebook；实验和数据对不上。
- 成功定义：`git clone` 后按 README 三条命令复现他的实验，指标差 < 1%。

### 4.2 P2 应用工程师（次角色）

- 画像：会 Python，调过模型 API，不熟分布式训练。
- 目标：拿开源小模型 + 自己的业务数据，做出一版能对比的效果。
- 痛点：不知道选哪个引擎、参数怎么配、怎么证明有效。
- 成功定义：不改代码，只改 YAML，跑完能看到基座 vs 微调的对比。

### 4.3 P3 外部 Agent（系统角色）

- 形态：Claude Code / Cursor 等编码 Agent，通过 CLI 或 MCP 驱动框架。
- 需求：命令幂等、输出结构化 JSON、错误码可判、危险动作要审批。
- 约束：Agent 只出方案与调用工具，执行由 Runtime 完成（见 `AGENTS.md` §3.5）。

### 4.4 P4 数据 Agent（系统角色，v0.1 重点）

- 形态：一套 AGENTS workflow（流程文档 + 结构化工具）+ 可选内置 runner。
- 职责：数据格式识别、清洗策略制定、数据收集。
- 约束：产出只写 `proposals/`，执行必须经人工批准；无 LLM 时降级为规则引擎。

## 5 用户故事地图

横轴是用户从零到交付的活动，纵轴是发布切片。

| 活动 | v0.1（本文） | v0.2 | 以后 |
| --- | --- | --- | --- |
| 建项目 | init 骨架、统一校验 | 项目模板 | 模板市场 |
| 收数据 | 本地 / URL / ModelScope 登记 | HF dataset、对象存储 | 数据库直连 |
| 识格式 | inspect 产出 profile.json | 多文件合并、嵌套 JSON | 自动 schema 推断 |
| 定策略 | Agent 出 proposals + diff | 策略库、跨项目复用 | 自动调参 |
| 洗数据 | 规范化 / 去重 / 过滤 / 划分 / 版本 | 合成数据（审批） | — |
| 配方案 | YAML + SDK 同构 | recipe 继承与覆盖 | — |
| 跑训练 | LLaMA-Factory adapter、本机冒烟 | Unsloth adapter | 多机多卡 |
| 看训练 | status / logs / metrics / 失败诊断 | 实时曲线 | — |
| 评测 | 基座对比 + 抽样报告 | LLM Judge | 人工评审流 |
| 交付 | merge / export / manifest | 量化、推送 Hub | — |
| 复用 | recipe save / apply | 跨项目继承 | — |
| 恢复 | resume（带兼容性检查） | 自动重试 | — |

## 6 故事清单

优先级：P0 = v0.1 必须；P1 = v0.1 有余力或 v0.2 初。

### 6.1 项目（PROJ）

#### US-PROJ-001 生成项目骨架（P0）

**作为** 算法工程师，**我想** 用一条命令建出标准目录，**以便** 不用记结构、也不复制旧项目。

- Given 一个空目录，When `ftflow init demo`，Then 生成 `project.yaml` 与 `datasets/ pipelines/ recipes/ experiments/ artifacts/ reports/` 七类路径，`ftflow validate demo` 退出码 0。
- Given 目标目录已有 `project.yaml`，When 再次 init，Then 拒绝，退出码 2，提示 `--force`。
- 约束：骨架内置 3 行示例数据与一个 `hello` recipe，init 完即可跑通 validate。

#### US-PROJ-002 统一校验（P0）

**作为** 工程师，**我想** 在开跑前一次查出配置、目录、引用的问题，**以便** 不把时间耗在启动失败上。

- Given 一份字段名写错的 `project.yaml`，When `ftflow validate`，Then 退出码 2，输出 JSON Pointer（如 `/training/learning_rate`）与候选字段名。
- Given 管线引用了不存在的 `datasets/processed/v001`，When validate，Then 报 `MISSING_REF` 并给出应先生成的命令。
- Given 全部合法且带 `--json`，Then 输出 `{"ok": true, "errors": [], "warnings": []}`。

### 6.2 数据（DATA）

#### US-DATA-001 登记数据来源（P0）

**作为** 工程师，**我想** 把本地文件、URL、ModelScope 数据集登记进项目，**以便** 后续步骤只认来源 ID。

- Given 一个 20 行 JSONL，When `ftflow data add ./raw.jsonl --id raw`，Then 复制进 `datasets/source/raw/`，写 `sources.lock`（路径、大小、sha256、时间）。
- Given 同一文件重复登记，When 再次 add，Then 哈希一致不重复拷贝，退出码 0。
- Given 一个 404 的 URL，When add，Then 退出码 4，不留半成品目录。

#### US-DATA-002 格式识别与数据画像（P0）

**作为** 工程师，**我想** 知道这批数据长什么样，**以便** 决定怎么清洗、能不能直接训。

- Given 一个 chat JSONL，When `ftflow data inspect --source raw`，Then 生成 `reports/profile.json`：字段名、类型、缺失率、长度分位（p50/p90/p99）、token 估算、重复率、语言分布、候选 schema（chat / instruct / preference）与置信度。
- Given 10 万行、1 GB 以内的文件，When inspect，Then 10 秒内返回（本机 M4）。
- Given 无法解析的文件，When inspect，Then 退出码 3，输出前 5 行的错误位置。

#### US-DATA-003 字段映射与格式转换（P0）

**作为** 工程师，**我想** 把不同来源的数据统一成三种训练 schema，**以便** 换模型不用改数据。

- Given 字段为 `question/answer` 的 JSONL，When 配 `normalize.with: {schema: chat, field_map: {...}}`，Then 输出 `messages: [{role, content}]`，行数不变，坏行落 `rejects.jsonl` 并计数。
- Given 坏行比例 > 5%，When build，Then 默认中止，退出码 5，提示放宽阈值或修数据。

#### US-DATA-004 清洗管线（P0）

**作为** 工程师，**我想** 用声明式步骤做去重、过滤、脱敏、划分，**以便** 清洗过程可版本化、可重跑。

- Given 含 12% 重复的数据，When 配 `dedupe: {method: exact_then_minhash, threshold: 0.9}`，Then 输出重复率与删除行数，`dataset.yaml` 记录每步参数。
- Given 同一 Spec 重跑且输入哈希未变，Then 命中缓存，秒级返回，产物哈希不变。
- Given 划分 0.9/0.05/0.05 与 seed 42，When 重跑，Then 三份文件逐字节一致。

#### US-DATA-005 数据集版本（P0）

**作为** 工程师，**我想** 每次构建产出一个不可变版本，**以便** 实验能指回确切的数据。

- Given 首次 build，When 完成，Then 生成 `datasets/processed/v001/` 与 `dataset.yaml`（父版本、步骤、参数、seed、工具版本、文件哈希、行数）。
- Given 已有 v001，When 改一条过滤规则再 build，Then 生成 v002，v001 不被修改。
- Given 训练引用 v002，When v002 被删，Then 启动前 validate 报错。

#### US-DATA-006 质量报告（P1）

**作为** 工程师，**我想** 训练前看一页质量结论，**以便** 判断这批数据值不值得训。

- Given 任意一次 build，When 完成，Then 写 `reports/data_quality.json`（维度、阈值、通过与否）与 `summary.md`（≤ 40 行）。
- Given 语言分布与配置不符，When 生成报告，Then 标 WARN 并给出占比。

### 6.3 数据 Agent（AGENT）

形态：流程文档 + 结构化工具 + 可选 runner。三条命令 `data inspect` / `agent data` / `agent apply` 是工具层；流程文档是给外部 Agent 读的说明书；`ftflow agent data --run` 是内置 runner（v0.1 可只做规则模式）。

#### US-AGENT-001 格式识别与 schema 建议（P0）

**作为** 工程师，**我想** 让 Agent 看完画像后告诉我这批数据属于哪种 schema、哪里不对，**以便** 少走弯路。

- Given `profile.json`，When ~~`ftflow agent data --source raw --dry-run`~~ → `ftflow agent data <name> --dry-run`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：`<name>` 必填、只有 `--sources` 无 `--source`），Then 输出 ~~`proposals/schema-v1.yaml`~~ → `agent/proposals/<name>/schema-v1.yaml`（2026-11-15，原因：按 AGENTS.md §6.7 #7 订正路径，提案不落生成工程），含判断、置信度、证据（字段路径 + 样例）、需人工确认的点。
- Given 未配置 LLM key，When 同上，Then 走确定性规则（字段名与结构匹配），仍产出同一文件，标 `mode: rule`。

#### US-AGENT-002 清洗策略生成（P0）

**作为** 工程师，**我想** 让 Agent 给出一份可审阅的清洗策略，**以便** 用 diff 评审它，而不是翻聊天记录。

- Given `profile.json` 与目标描述（如「客服对话，中文，去重，长度 4–2048」），When `ftflow agent data --plan`，Then 生成 `proposals/cleaning-v1.yaml`（步骤、参数、阈值、预期影响）与相对现有 pipeline 的 diff。
- Given 策略含删除步骤，When 输出，Then 标 `requires_approval: true` 并给影响行数估算。
- 约束：Agent 只写 `proposals/` 与 `pipelines/` 的 diff，不执行、不改 `datasets/`。

#### US-AGENT-003 数据收集（P1）

**作为** 工程师，**我想** 让 Agent 按来源清单把数据拉齐并去重，**以便** 不写下载脚本。

- Given 三个来源（本地目录、HTTP URL、ModelScope id），When `ftflow agent data --collect`，Then 落 `datasets/source/<id>/`，写 `sources.lock` 与来源清单（含许可证字段）。
- Given 两个来源内容重叠，When collect 完成，Then 报告跨来源重复率，不自动删除，等审批。
- Given 单次拉取 > 2 GB 或涉及付费 API，When 未加 `--approve`，Then 中止，退出码 6。

#### US-AGENT-004 审批与执行分离（P0）

**作为** 工程师，**我想** 让 Agent 出方案、我点确认、Runtime 去执行，**以便** 出错时知道是谁动的。

- Given 一份待执行 `proposals/cleaning-v1.yaml`，When `ftflow agent apply proposals/cleaning-v1.yaml`，Then 打印将执行的动作与影响，要求交互确认（或 `--yes`）。
- Given 用户拒绝，Then 不产生任何数据变更，退出码 0，记审计。
- Given 执行完成，When 查看 `experiments/agent/audit.jsonl`，Then 有提案 id、批准时间、执行命令、产物哈希。

### 6.4 配置（SPEC）

#### US-SPEC-001 YAML 配置（P0）

**作为** 工程师，**我想** 用一份 YAML 描述数据、模型、训练、评测，**以便** 进 git、可 review。

- Given `project.yaml` 含 data / model / training / evaluation / agent 五段，When `ftflow validate`，Then 0 error；缺必填字段时报字段路径与一个示例。
- Given 只改 `training.backend: llamafactory → unsloth`，When validate，Then 只报该后端不支持的能力项，不报无关字段。

#### US-SPEC-002 Python SDK（P0）

**作为** 工程师，**我想** 在脚本或 notebook 里用同一份 Spec 跑训练，**以便** 接 CI 或做批量实验。

- Given `from ftflow import Project; p = Project.load("demo")`，When `p.validate()`，Then 返回结构化结果；`p.train(recipe="qlora")` 与 CLI 产出同一个实验目录结构。
- Given SDK 与 CLI 执行同一动作，When 对比 `cmd.json`，Then 除时间戳外一致。

#### US-SPEC-003 三入口同构（P1，v0.2 验收）

**作为** 工程师，**我想** 让 GUI / YAML / SDK 落到同一份 Spec，**以便** 换入口不改行为。

- Given GUI 导出一个项目，When 与手写 YAML 对比，Then Spec 语义等价（字段级 diff 为空）。
- v0.1 只保证 YAML 与 SDK；GUI 侧先留 Spec 导出接口。

### 6.5 训练（RUN）

#### US-RUN-001 启动训练（P0）

**作为** 工程师，**我想** 一条命令起训并自动建实验目录，**以便** 每次运行都有身份证。

- Given 校验通过的项目与 recipe，When `ftflow train run --recipe recipes/qlora_sft.yaml`，Then 创建 `experiments/exp-001/`，写 `cmd.json`（完整命令、引擎版本、git hash、数据版本）与 `status.json`（queued → running）。
- Given 本机 MPS 与 0.5B 模型，When 跑 10 步冒烟，Then 退出码 0，`metrics.csv` 10 行，`artifacts/adapters/exp-001/` 存在。
- Given 已有 exp-001，When 再跑，Then 建 exp-002，不覆盖。

#### US-RUN-002 监控与日志（P0）

**作为** 工程师，**我想** 看进度、loss、显存，**以便** 判断要不要停。

- Given 正在训练的 exp，When `ftflow status --json`，Then 输出阶段、步数、loss、lr、显存、ETA、最近错误。
- Given `ftflow logs exp-001 -f`，When 训练输出新行，Then 5 秒内出现在终端，不阻塞。
- Given 训练结束，When `ftflow status`，Then 终态为 succeeded / failed，并给报告路径。

#### US-RUN-003 断点恢复（P1）

**作为** 工程师，**我想** 从中断处继续，**以便** 不浪费已跑的步数。

- Given 有 `checkpoint-100`，When `ftflow train resume exp-001`，Then 从 100 步继续，`cmd.json` 标 `resumed_from`。
- Given 用户改了 LoRA rank 再 resume，When 启动，Then 拒绝，退出码 7，提示先 merge。

#### US-RUN-004 失败诊断（P1）

**作为** 工程师，**我想** 失败时拿到可执行的原因，**以便** 不读 2000 行日志。

- Given OOM 失败，When 训练退出，Then `error.json` 含 `code: OOM`、峰值显存、建议（batch → N、cutoff_len → M），并保留最近 checkpoint。
- Given 引擎版本不符，When preflight，Then 拒绝启动并给出安装命令。

#### US-RUN-005 预检（P0）

**作为** 工程师，**我想** 起训前知道环境够不够，**以便** 不白等十分钟。

- Given 无 GPU，When `ftflow train preflight`，Then 报 `NO_GPU`；加 `--allow-cpu` 可继续冒烟。
- Given 磁盘剩余 < 10 GB，When preflight，Then 报 `LOW_DISK` 并给所需空间估算。

### 6.6 评测（EVAL）

#### US-EVAL-001 基座对比评测（P0）

**作为** 工程师，**我想** 自动对比微调前后，**以便** 证明这次训练有用。

- Given 已训 exp 与 test 集，When `ftflow eval run --exp exp-001 --compare-with-base`，Then 生成 `reports/evaluation.json`（指标、样本数、基座 vs 微调）与 20 条抽样对照。
- Given 评测集与训练集有重叠，When eval，Then 阻断并列出重叠样本 id。

#### US-EVAL-002 评测报告（P1）

**作为** 工程师，**我想** 把结果直接发给同事，**以便** 不用解释 JSON。

- Given `evaluation.json`，When `ftflow report eval --exp exp-001`，Then 生成 markdown（≤ 60 行），含结论、指标表、3 条失败样例。

### 6.7 交付（DELIV）

#### US-DELIV-001 导出与登记（P0）

**作为** 工程师，**我想** 把 adapter 导出成可加载的产物，**以便** 交给推理侧。

- Given 训练完成，When `ftflow export adapter --exp exp-001 --merge`，Then `artifacts/adapters/exp-001/` 下有 adapter 配置与可选合并权重，并写 `artifacts/manifest.json`（实验 id、基座、数据版本、哈希）。
- Given merge 因显存不足失败，Then 保留未合并 adapter，退出码 8，给 CPU 合并命令。

### 6.8 复用（RECIPE）

#### US-RECIPE-001 存配方（P0）

**作为** 工程师，**我想** 把一次成功的配置存成配方，**以便** 下个项目直接用。

- Given exp-001 成功，When `ftflow recipe save --exp exp-001 --name qlora-qwen`，Then 生成 `recipes/qlora-qwen.yaml`，只含可移植字段（无绝对路径、无 exp id）。
- Given 配方含 `{{model}}` 变量，When 在新项目 apply，Then 提示填值；未填则 validate 报错。

#### US-RECIPE-002 套用配方（P1）

**作为** 工程师，**我想** 一条命令套配方并覆盖少量字段，**以便** 复用但不失灵活。

- Given 两个项目，When `ftflow recipe apply qlora-qwen --set model.id=Qwen/Qwen2.5-1.5B-Instruct`，Then 更新 `project.yaml` 的 training 段，其余字段不变。

### 6.9 后端（ADAPT）

#### US-ADAPT-001 后端能力声明（P0）

**作为** 工程师，**我想** 让框架告诉我某个后端支持什么，**以便** 不配一个跑不了的组合。

- Given `ftflow backend list --json`，Then 输出每个 adapter 的 task / method / 精度 / 多卡 / 量化能力与版本。
- Given 选了不支持的组合（如 MPS 上的 8bit），When validate，Then 报 `UNSUPPORTED_COMBO` 并给候选。

#### US-ADAPT-002 第二个后端接入（P1，v0.2）

**作为** 维护者，**我想** 加 Unsloth 只写 adapter，**以便** 抽象被真实检验。

- Given 新增 `adapters/unsloth`，When 跑同一套契约测试，Then 全绿，diff 不含 `core/`。
- Given 同一 Spec 切后端，When 训练，Then 目录结构与报告结构一致。

## 7 关键旅程

### 7.1 冷启动：从一堆 JSONL 到可对比的适配器

1. `ftflow init cs-bot && cd cs-bot`
2. 数据放进 `datasets/source/raw.jsonl`，`ftflow data add ./raw.jsonl --id raw`
3. `ftflow data inspect --source raw` → `reports/profile.json`
4. `ftflow agent data --source raw --plan` → `proposals/cleaning-v1.yaml` + diff
5. 人工改两处阈值，`ftflow agent apply proposals/cleaning-v1.yaml`
6. `ftflow data build` → `datasets/processed/v001` + 质量报告
7. 写 `recipes/qlora_sft.yaml`，`ftflow validate`
8. `ftflow train preflight && ftflow train run --recipe recipes/qlora_sft.yaml`
9. `ftflow status --watch` / `ftflow logs -f`
10. `ftflow eval run --exp exp-001 --compare-with-base`
11. `ftflow export adapter --exp exp-001 --merge`
12. `ftflow recipe save --exp exp-001 --name qlora-qwen`

### 7.2 换环境：Mac 冒烟 → Linux 真训

同一项目只改 `runtime.env` 与 `training.backend_options`，其余命令不变。`cmd.json` 记录两边差异，便于解释「为什么本机 10 步、服务器 3 轮」。

## 8 契约

### 8.1 项目目录

```text
<project>/
  project.yaml
  datasets/{source,processed,validated}/ + dataset.yaml
  pipelines/{data,training,evaluation}_pipeline.yaml
  recipes/*.yaml
  experiments/exp-<NNN>/
  artifacts/{checkpoints,adapters,exports}/
  reports/{data_quality,evaluation}.json
  proposals/           # Agent 产出，只读审阅
```

### 8.2 一次运行的产物

```text
experiments/exp-001/
  status.json      # 状态机与时间戳
  events.jsonl     # 阶段事件，追加写
  cmd.json         # 完整命令、引擎版本、git hash、数据版本
  metrics.csv      # step, loss, lr, vram_mb, tokens_per_s
  logs/train.log
  summary.md       # 5 行结论
```

### 8.3 project.yaml 最小示例

```yaml
apiVersion: ftflow/v1
kind: TrainingProject
metadata: {name: cs-bot, version: 0.1.0}
data:
  sources:
    - {id: raw, type: local, path: datasets/source/raw.jsonl}
  pipeline:
    - {id: inspect}
    - {id: normalize, with: {schema: chat, field_map: {question: user, answer: assistant}}}
    - {id: dedupe, with: {method: exact_then_minhash, threshold: 0.9}}
    - {id: quality_filter, with: {min_chars: 4, max_chars: 2048, language: zh}}
    - {id: split, with: {train: 0.9, valid: 0.05, test: 0.05, seed: 42}}
model: {id: Qwen/Qwen2.5-0.5B-Instruct, source: modelscope}
training:
  steps:
    - {task: sft, method: qlora, backend: llamafactory}
  backend_options: {quantization: 4bit, cutoff_len: 1024}
  hyperparameters: {epochs: 1, lr: 1.0e-4, batch_size: 1, grad_accum: 8}
evaluation: {enabled: true, compare_with_base: true, metrics: [loss, perplexity]}
agent:
  mode: assisted
  allow: [inspect_data, propose_cleaning, collect_data]
  require_approval: [delete_data, paid_generation, gpu_job]
runtime: {env: local}
```

### 8.4 命令与退出码

所有命令支持 `--json`，输出 `{ok, code, message, hint, data}`。

| 退出码 | 含义 |
| --- | --- |
| 0 | 成功（含幂等命中缓存） |
| 2 | 配置或校验错误 |
| 3 | 数据解析失败 |
| 4 | 来源不可达 |
| 5 | 数据质量门未过 |
| 6 | 需要人工审批 |
| 7 | 恢复或兼容性错误 |
| 8 | 导出失败 |
| 9 | 训练失败（含 OOM） |
| 10 | 环境预检失败 |
| 11 | 泄漏 / 重叠阻断 |

## 9 非功能需求

| # | 要求 | 判据 |
| --- | --- | --- |
| NFR-01 | 可复现 | 同 Spec、同数据版本、同 seed、同硬件，两次运行指标差 < 1% |
| NFR-02 | 离线可用 | 除模型下载外不依赖公网；无 LLM key 时核心链路可用 |
| NFR-03 | 幂等 | `data build` 重复执行命中缓存，10 秒内返回，产物哈希不变 |
| NFR-04 | 结构化输出 | 所有命令 `--json` 可解析；错误含 code / message / hint |
| NFR-05 | 资源上限 | 0.5B QLoRA 冒烟在 24 GB MPS 上峰值 < 8 GB |
| NFR-06 | 性能 | 10 万行且 ≤ 1 GB 的 inspect < 10 s；1 GB 数据 build < 5 min |
| NFR-07 | 安全 | 密钥只从 env / `.env` 读；日志脱敏；数据内容不进入 prompt 之前先脱敏 |
| NFR-08 | 可观测 | 每个阶段一条事件，含时间、输入哈希、耗时、状态 |

## 10 异常与降级

| 场景 | 行为 | 退出码 |
| --- | --- | --- |
| 格式无法识别 | 给候选 schema 与置信度，不猜着跑 | 3 |
| 坏行率 > 5% | 中止，坏行落 `rejects.jsonl` | 5 |
| 无 GPU | 默认拒绝；`--allow-cpu` 仅冒烟 | 10 |
| OOM | 保留最近 checkpoint，给降参建议 | 9 |
| 引擎版本不符 | preflight 拒绝，给安装命令 | 10 |
| 断点与当前配置不兼容 | 拒绝 resume，提示 merge 后新训 | 7 |
| 评测集与训练集重叠 | 阻断导出与发布 | 11 |
| Agent 提议涉及删除 / 付费 / 大规模抓取 | 停下等审批 | 6 |

## 11 里程碑

| 里程碑 | 内容 | 覆盖故事 | 出口判据 | 预估 |
| --- | --- | --- | --- | --- |
| M0 骨架 | init / validate / backend list | PROJ-001, PROJ-002, SPEC-001, ADAPT-001 | validate 全绿，3 个单测通过 | 3 天 |
| M1 数据 | add / inspect / normalize / build / 版本 | DATA-001…005, AGENT-001, AGENT-002, AGENT-004 | 本机 1 万行跑通，v001 可复现 | 1 周 |
| M2 训练冒烟 | adapter + run / status / preflight | RUN-001, RUN-002, RUN-005, SPEC-002 | M4 上 0.5B 10 步退出码 0 | 1 周 |
| M3 评测交付 | eval / export / report | EVAL-001, EVAL-002, DELIV-001 | 基座对比报告 + adapter 产物 | 1 周 |
| M4 复用恢复 | recipe / resume / 诊断 | RECIPE-001, RECIPE-002, RUN-003, RUN-004 | 配方跨项目复用 + 断点恢复 | 1 周 |
| M5 第二后端 | Unsloth adapter | ADAPT-002 | 契约测试双后端全绿 | v0.2 |

## 12 依赖与风险

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| LLaMA-Factory CLI 在版本间变动 | adapter 失效 | 固定版本 + 命令行契约测试 + 只依赖 CLI 不 import 内部 |
| MPS 缺算子或精度不支持 | 本机冒烟失败 | 只承诺 SFT + QLoRA 冒烟，不承诺性能结论 |
| 数据格式长尾 | 用户数据进不来 | v0.1 只支持 3 种 schema，未知给候选不硬转 |
| Agent 策略不可靠 | 洗错数据 | 只出 proposals + 影响行数 + 人工确认 |
| 0.5B 太小看不出效果 | 评测无意义 | 冒烟只验链路，效果评估用 ≥ 1.5B |
| 单人开发范围蔓延 | 交付延期 | 里程碑按故事切片，M5 之后一律进 v0.2 |

## 13 决策记录

| 议题 | 决定 | 理由 |
| --- | --- | --- |
| 入口顺序 | CLI + Python SDK 先行 | 执行层先稳定，GUI 复用同一份 Spec |
| 算法组合 | 方法串联 + 配方复用 | 先把单段做扎实；`training.steps` 预留，v0.1 只跑一段 |
| Agent 形态 | AGENTS workflow（流程文档 + 结构化工具 + 可选 runner） | 外部 Agent 可直接读流程驱动 CLI；无 LLM 时降级规则 |
| 后端顺序 | LLaMA-Factory 先，Unsloth 第二 | 覆盖最广的引擎先打通，第二个用来检验抽象 |
| 主要用户 | 算法 / 应用工程师 | 会 Python、懂 LoRA，不需要低代码 |

## 14 参考

- `docs/temp.md`：产品定位、三层架构、九段 DAG、三入口统一。
- `AGENTS.md`：分层与依赖、Agent 边界、审批门、训练红线。
- `vibe_coding/templates/agents-md-init`：文档纪律与四元组写法。
- `vibe_coding/templates/training-finetune`：训练/续训/评测的工程教训（LESSONS L1–L13）。
- 仓库内既有 spec / ADR：已查，无（2026-11-03）。

## 15 开放问题

| # | 问题 | 影响 | 期限 |
| --- | --- | --- | --- |
| Q1 | 数据超过内存（> 2 GB）怎么处理：v0.1 限 1 GB 报错，还是直接上 DuckDB 流式 | 影响 M1 工作量 | M1 开工前 |
| Q2 | 模型下载走 ModelScope SDK 还是 HTTP + 校验和 | 影响离线可用性与依赖 | M2 开工前 |
| Q3 | 内置 runner（`agent data --run`）是 v0.1 必需，还是先只给流程文档 + 规则模式 | 影响 AGENT 故事范围 | M1 开工前 |
| Q4 | 首批评测指标选哪些：loss / PPL / 任务准确率 / LLM Judge | 影响 EVAL 故事 | M3 开工前 |
| Q5 | GUI 是 v0.2 固定排期，还是 CLI 稳定后再定 | 影响路线图 | M2 结束 |
