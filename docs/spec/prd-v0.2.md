# PRD v0.2.3 · ftflow 平台

> 本项目是一个**平台**，不是一个训练项目。平台输入「想微调什么 + 手上有什么」，输出一个**可独立运行的训练工程**，并负责把它跑起来、追踪、对比、导出。
> 本文以用户故事为主线。v0.1 已被本版取代，保留作对比。

| 项 | 取值 |
| --- | --- |
| 版本 | v0.2.3 草案（增补远程部署与 GUI） |
| 日期 | 2026-11-03 |
| 负责人 | rs |
| 评审状态 | ~~待评审~~ → 已被现行 [prd-v1.0.md](prd-v1.0.md) 取代，本文件保留作 v0.2.3 历史基线（2026-12-26） |
| 上游文档 | 历史产品设想文档（已归档移除，见 git 历史）、`AGENTS.md`（工程约束）、PRD v0.1（已归档移除，见 git 历史） |
| 本文范围 | 平台形态与生成物契约；教师蒸馏的数据与成本契约；GUI 只写边界，不展开 |
| 修订 | v0.2.1：新增第五入口 E 与 DISTILL 故事组、蒸馏目录与契约、成本闸门；里程碑插入 M6。v0.2.2：后台任务（Podman + supervisor）、重启自愈、工程管理与 git 版本。v0.2.3：SSH 远程部署与远端 agent；GUI 提前到 v0.1 |

> **模块化拆分（2026-11-03）**：57 个故事已拆到 [docs/spec/modules/](modules/README.md)（11 个模块）。开发以模块文件为准；本文件保留为 v0.2.3 全量基线，两边冲突时以模块文件为准并回写本文件。

## 1 定位

平台做六件事：**生成工程、跑起来、托管后台、对比迭代、造数据、点开界面管**。

- **生成**：给一段目标描述和一份数据，产出一个目录，里面有数据准备、训练、评测、推理服务的薄封装脚本与配置。
- **运行**：平台负责调度、监控、恢复、远程派发；工程本身也能脱离平台跑。
- **对比**：同一批数据上跑多个模型与配方，产出可比较的报告。
- **造数据**：教师（远程 LLM API 或本地模型）按种子批量产出带思考链的样本，过质量闸门后走同一条数据管线；学生 SFT 学「先想再答」。
- **托管**：一键把训练放进后台容器，supervisor 守心跳、失败重启并做白名单内自愈；工程列表、归档与 git 版本由平台统一管。
- **看板**：`ftflow web` 起本地界面，五条入口、后台任务与远程目标都能点；按钮背后调同一套 API，不另写一份逻辑。

一句话验收：**导出的工程拷到一台干净机器上，`pip install -r requirements.txt && bash launch.sh` 能跑通，且代码里没有一行 `import ftflow`。**

### 1.1 三个对象的边界

| 对象 | 是什么 | 谁负责 |
| --- | --- | --- |
| Workspace | 平台根目录，管多个工程、缓存、远程目标 | 平台 |
| Project | 生成的工程，一个目录，可导出、可独立运行 | 生成器产出，用户拥有 |
| Run | 一次执行（exp-001），有状态、日志、产物 | 平台调度，工程执行 |

平台不拥有训练代码：生成物是用户的资产，平台只是生成器和调度器。

## 2 问题与边界

### 2.1 今天工程师怎么做

- 想微调一个模型：翻引擎文档、抄示例脚本、改数据格式、试参数，一天过去还没跑起来。
- 数据格式各来源不一致，清洗逻辑写在 notebook 里，换一批数据重写一遍。
- 换引擎（LLaMA-Factory ↔ Unsloth）要重写参数映射，配置语义只存在脑子里。
- 跑完不知道有没有变好：没有基座对比，没有固定测试集。
- 想试三个模型两个配方，只能手动排队、手动记结果。

### 2.2 我们不做什么

- 不重写训练算法：不写 attention、不写 kernel、不做分布式框架。
- 不做通用数据标注平台。
- v0.1 不做多机训练、多租户、RBAC、AutoML；~~GUI 在 v0.2~~ → GUI 已提前到 v0.1/M7（2026-12-26，与修订注记及现行实现一致）。
- 不锁定用户：生成的工程永远可以导出、可以手改、可以不用平台。

### 2.3 与现有工具的边界

| 工具 | 它是什么 | 我们的位置 |
| --- | --- | --- |
| LLaMA-Factory | 训练引擎 | 我们生成调用它的脚本，不替换它 |
| Unsloth | 训练引擎（v0.2 接入） | 同上，作为第二个 adapter 检验抽象 |
| Axolotl | YAML 配置式训练 | 我们生成可读脚本，并补数据管线与对比 |
| MLflow | 实验追踪 | 平台内可选对接，不自研指标库 |
| Dagster | 资产编排 | 平台自带轻量 DAG，按需再引入 |
| Distilabel / NeMo Curator | 数据合成与清洗库 | 不重造合成框架；教师蒸馏的调度、成本闸门与追溯由平台做，清洗算子可复用 |
| Podman | 容器运行时 | 平台生成镜像与运行参数、盯容器的生命周期；不重造运行时 |
| OpenSSH / 自建 agent | 远程执行通道 | 用 SSH 装 agent、建隧道；不重造连接层与密钥管理 |
| FastAPI + React | 本地界面 | 直接复用控制面 API 与 Spec schema；前端不写业务规则 |
| git | 版本管理 | 每个工程一个仓库，平台做 init / 检查 / tag / 归档；不重造 diff 与合并 |

### 2.4 平台与生成物的职责边界

| 能力 | 平台 | 生成物 |
| --- | --- | --- |
| 理解目标、规划方案 | ✓ | — |
| 数据采集与策略提议 | ✓ Agent 提议，人工批准 | — |
| 数据清洗 | 生成 pipeline，可代跑 | ✓ `data/prepare.py` 独立可跑 |
| 训练 | 调度、监控、重试、派发 | ✓ `train/train.py` 调引擎 CLI |
| 评测 | 汇总、跨 run 对比 | ✓ `eval/evaluate.py` 产报告 |
| 推理服务 | 生成模板与起服命令 | ✓ `serve/app.py` 独立可跑 |
| 实验追踪 | ✓ 控制面记录 | 只落自己的 `reports/` |
| 迁移 | 导出 | ✓ 不依赖平台 |

## 3 目标与非目标

### 3.1 v0.1 成功标准

1. `ftflow new` 从一份 JSONL + 一句目标生成完整工程；`ftflow run --smoke` 在本机 M4 上跑通 0.5B QLoRA 10 步，退出码 0。
2. `ftflow export` 到干净目录，`ftflow verify --standalone` 在无平台环境（新 venv 或 Docker）跑通 README 三条命令，退出码 0。
3. `ftflow import` 接管一个已有的 `train.sh`，能跑起来并产出 run 记录，不改原脚本。
4. `ftflow sweep` 跑 2 个模型 × 1 个配方，产出对比表并给出推荐，GPU 任务串行。
5. `ftflow serve` 起一个 FastAPI，`/health` 返回 200，`/v1/chat/completions` 能返回一条补全。
6. 无 LLM key 时，`plan` 与 `agent data` 降级为确定性规则，仍能生成可用工程。
7. `ftflow distill run --limit 20` 用远程教师生成 20 条带 `reasoning_content` 的样本，`data build` 产出 vNNN，学生用它跑通 10 步 SFT；成本可查、中断可续（无 key 时用录制 fixture 回放，判据相同）。
8. `ftflow run --detach` 后台跑通一次：关终端 60 秒后仍 running、心跳 ≤ 10 秒、失败按 3 次策略重启；`project list` 能看到阶段、最近 run、磁盘与 git 状态。
9. `ftflow deploy gpu-01` 在一台 Linux 主机装好远端 agent，`ftflow run --target gpu-01 --detach` 跑完一次训练并回传产物；本机断网 10 分钟不影响。
10. `ftflow web` 起本地界面，工程、数据、蒸馏、训练、日志、远程目标都能在页面上点完；同一操作与 CLI 结果一致。

### 3.2 非目标（v0.1 不做）

- Unsloth 后端（v0.2，见 US-ADAPT-002）。
- 多方法串联的实际执行（Spec 预留 `training.steps`，v0.1 只跑一段）。
- logits 级 KD（需要教师与学生同机，v0.1 不做；远程教师只能做序列级蒸馏）。
- 人工评审流（LLM Judge 可选，见 US-EVAL-001）。
- 在线蒸馏的实现（P1，v0.2 的 M9；v0.1 只留接口与数据契约）。
- 多机训练、K8s、多租户。
- Docker 运行时（只支持 Podman；docker 命令兼容层 v0.2 再议）。
- 删除工程目录（v0.1 只归档；删除走审批，v0.2 再做）。

## 4 角色

### 4.1 P1 算法工程师（主）

- 画像：3 年经验，写 PyTorch，手上有 1–8 张卡，做过 LoRA。
- 目标：一周内把业务数据训到能评测，并且别人能复现。
- 痛点：脚本不可复现；换引擎重写；数据清洗靠 notebook。
- 成功定义：导出的工程别人三条命令能跑，指标差 < 1%。

### 4.2 P2 应用工程师

- 画像：会 Python，调过模型 API，不熟分布式。
- 目标：拿开源小模型 + 业务数据，快速出一版能对比的效果。
- 痛点：不知道选哪个模型、参数怎么配、怎么证明有效。
- 成功定义：不改代码，只改目标描述与数据，一次生成、一次跑通。

### 4.3 P3 平台 / ML 工程师

- 画像：公司里维护训练平台或 CI 的人，已有脚本与 GPU 机器。
- 目标：把已有训练脚本接进来，统一跑、统一记、批量比。
- 痛点：每人的脚本一套参数；结果散在各自机器上。
- 成功定义：`ftflow import` 后不动原脚本，产出统一的 run 记录与对比。

### 4.4 P4 数据 Agent（系统角色）

- 形态：AGENTS workflow（流程文档 + 结构化工具）+ 可选内置 runner。
- 职责：数据格式识别、清洗策略制定、数据收集。
- 约束：产出只写 workspace 的 `agent/proposals/`，执行必须人工批准；无 LLM 时降级规则。

## 5 五种入口

用户从哪一步进来，平台就给哪条路径。五条都是正式入口。

| 入口 | 起点 | 命令 | 产出 | 优先级 |
| --- | --- | --- | --- | --- |
| A 有数据 | 一份 JSONL / CSV / 目录 | `ftflow new cs-bot --data ./raw.jsonl --goal "客服问答，中文"` | 完整工程 + 数据画像 + 首版 recipe | P0 |
| B 有目标 | 只有一句话目标 | `ftflow plan cs-bot --goal "..."` → Agent 收集数据 → `new` | 数据需求清单 + 采集记录 + 工程 | P1 |
| C 有代码 | 已有的 `train.sh` / 目录 | `ftflow import my-proj --from ./train.sh` | 包装后的工程 + 统一 run 记录 | P1 |
| D 要对比 | 一个工程 + 多个候选 | `ftflow sweep cs-bot --models A,B --recipes r1,r2` | 多个 run + 对比报告 + 推荐 | P1 |
| E 有教师 | 只有种子问题或少量样本，想用强模型批量造思考数据 | `ftflow distill plan` → `ftflow distill run` | 带思考链的数据集 + 成本与通过率报告 | P0 |

v0.1 必须把 A 与 E 做完整；B/C/D 各有一条可演示路径，不追求覆盖全部参数。

## 6 用户故事地图

| 活动 | v0.1 | v0.2 | 以后 |
| --- | --- | --- | --- |
| 接入 | new（有数据）、plan（有目标）、import（有代码） | 从模板/示例仓库接入 | 从平台市场接入 |
| 生成 | 工程骨架、薄封装脚本、recipe、服务模板 | 生成器可插拔模板 | 生成器学习用户偏好 |
| 审阅 | 生成物 diff、配置校验 | 网页审阅 | 评审流 |
| 执行 | 本地、远程 GPU 派发、冒烟模式 | 队列、自动重试 | 多机 |
| 观测 | status / logs / metrics / 诊断 | 实时曲线 | 告警 |
| 评测 | 基座对比、抽样报告、可选 LLM Judge | 评委一致性校准 | 人工评审 |
| 蒸馏 | 远程教师合成 + 预算闸门 + 缓存续跑 | 在线蒸馏（学生采样、教师批改） | 多教师投票、蒸馏专用 RL |
| 服务 | FastAPI 模板、本地起服 | vLLM 后端、量化 | 灰度发布 |
| 导出 | 独立工程 + 校验 | 推送仓库 | — |
| 对比 | sweep 2×1、对比表 | 多维搜索 | AutoML |
| 复用 | recipe 存用 | 跨工程继承 | 团队配方库 |

## 7 生成物：一个工程里有什么

```text
cs-bot/
  README.md              # 三条命令 + 目录说明
  project.yaml           # Spec：data / distill / runtime / model / training / evaluation / serve
  ftflow.lock            # 生成器版本、模板 hash、引擎版本、镜像 digest（运行时不读）
  .git/ .gitignore       # 工程自身版本库；datasets/、artifacts/、checkpoint 不入库
  data/
    prepare.py           # sources → 清洗(DuckDB 流式) → datasets/processed/vNNN
    pipeline.yaml
  distill/
    teacher.yaml         # 教师：provider / model / base_url / api_key_env / 采样参数
    prompts/*.yaml       # prompt 模板与版本
    tasks/*.jsonl        # 种子任务
    cache/               # 响应缓存（键含输入、prompt 版本、教师模型、参数）
    traces/vNNN.jsonl    # 合成结果 + 元数据（成本、判定、来源）
    reports/distill.json # 成本、通过率、拒绝原因分布
  train/
    train.py             # 组装引擎 CLI 参数并启动
    recipe.yaml
  eval/
    evaluate.py          # 加载 adapter，跑测试集，产 reports/evaluation.json
  serve/
    app.py               # FastAPI：/health、/v1/chat/completions
    Dockerfile
  launch.sh              # prepare → train → eval
  requirements.txt       # 钉死版本
  datasets/ experiments/ artifacts/ reports/
```

### 7.1 生成契约（`ftflow verify` 逐条检查）

| # | 契约 | 检查方式 |
| --- | --- | --- |
| G1 | 工程内 Python 不 import ftflow，只依赖 `requirements.txt` | `grep -rn "import ftflow"` 为空 |
| G2 | README 三条命令可复现 | 干净 venv 里逐条执行，退出码 0 |
| G3 | 所有路径相对工程根 | 在任意目录执行 `bash launch.sh` 都能跑 |
| G4 | 引擎与依赖版本钉死 | `requirements.txt` 与 `ftflow.lock` 有版本串 |
| G5 | 运行不依赖平台状态 | 删掉平台目录后 `launch.sh --smoke` 仍能跑 |
| G6 | 蒸馏数据可追溯 | 每条 trace 含 teacher_model、params_hash、prompt_version、trace_source、cost；缺失即 verify 失败 |

R1–R6 任一失败，`ftflow verify` 退出码 12。

## 8 故事清单

优先级：P0 = v0.1 必须；P1 = v0.1 有余力或 v0.2 初。

### 8.1 平台（WS）

#### US-WS-001 初始化 workspace（P0）

**作为** 工程师，**我想** 一条命令建好平台目录并看到有哪些工程，**以便** 不用记路径。

- Given 空目录，When `ftflow init`，Then 生成 `ftflow.yaml` 与 `projects/ cache/ registry/`，`ftflow list` 输出表头、退出码 0。
- Given 已有 workspace，When 再次 init，Then 拒绝，退出码 2，提示 `--force`。

### 8.2 生成（GEN）

#### US-GEN-001 从数据生成工程（P0）

**作为** 应用工程师，**我想** 给一份数据和一句目标就得到一个能跑的工程，**以便** 不用从零搭脚手架。

- Given 一份 20 行 chat JSONL 与目标「客服问答，中文」，When `ftflow new cs-bot --data ./raw.jsonl --goal "..."`，Then 生成 §7 目录与全部文件，`ftflow validate cs-bot` 退出码 0。
- Given 数据格式无法识别，When new，Then 退出码 3，列候选 schema 与置信度，不生成半成品工程。
- Given 生成完成，When 查看 `project.yaml`，Then data/model/training/eval/serve 五段齐全，model 与 recipe 有可解释的选择理由（写入 `reports/generation.md`）。

#### US-GEN-002 从目标生成计划（P1）

**作为** 应用工程师，**我想** 只有一句目标时先拿到数据需求清单，**以便** 知道要准备什么数据。

- Given 目标「电商售后对话，中文，控显存」，When `ftflow plan cs-bot --goal "..."`，Then 生成 `plan.md`：任务判断（SFT/偏好）、数据 schema 与规模建议、候选模型、显存估算、验收方式。
- Given 无 LLM key，When plan，Then 走规则模板，标 `mode: rule`，仍产出 `plan.md`。

#### US-GEN-003 生成薄封装脚本（P0）

**作为** 算法工程师，**我想** 生成的脚本短到能一眼读完，**以便** 需要时能直接改。

- Given 生成完成，When 打开 `train/train.py`，Then ≤ 200 行，只做参数组装、子进程调用、日志转发，不含训练循环。
- Given 引擎版本变化，When 重新生成，Then 脚本与 recipe 更新，`ftflow.lock` 版本串变化，手改过的文件给出 diff 不直接覆盖。

#### US-GEN-004 生成物自检（P0）

**作为** 工程师，**我想** 在交付前确认工程能独立跑，**以便** 不把一个只能在本机跑的工程给别人。

- Given 一个工程，When `ftflow verify cs-bot --standalone`，Then 在临时 venv（或 Docker）里按 README 三条命令执行，G1–G5 全过，退出码 0。
- Given 工程里残留 `import ftflow`，When verify，Then 报 `NOT_STANDALONE`，退出码 12。

### 8.3 导入（IMPORT）

#### US-IMPORT-001 接管已有脚本（P1）

**作为** 平台工程师，**我想** 把现有 `train.sh` 接进来，**以便** 统一记录与对比，不改原脚本。

- Given 一个 `train.sh`（含 torchrun 或 llamafactory-cli 调用），When `ftflow import my-proj --from ./train.sh`，Then 生成包装工程：`train/train.py` 调用原脚本，解析出数据路径、模型、超参写入 `project.yaml`。
- Given 原脚本需要环境变量，When import，Then 生成 `.env.example` 并在 README 写明，不把真实值写进仓库。
- Given 导入后运行，When `ftflow run my-proj`，Then 产出统一 `experiments/exp-NNN/`，原脚本文件哈希不变。

### 8.4 数据（DATA）

#### US-DATA-001 登记数据来源（P0）

**作为** 工程师，**我想** 把本地文件、URL、ModelScope 数据集登记进工程，**以便** 后续步骤只认来源 ID。

- Given 一个 20 行 JSONL，When `ftflow data add cs-bot ./raw.jsonl --id raw`，Then 复制进 `datasets/source/raw/`，写 `sources.lock`（路径、大小、sha256、时间）。
- Given 同一文件重复登记，When 哈希一致，Then 不重复拷贝，退出码 0。
- Given 404 的 URL，When add，Then 退出码 4，不留半成品目录。

#### US-DATA-002 格式识别与画像（P0）

**作为** 工程师，**我想** 知道这批数据长什么样，**以便** 决定怎么清洗、能不能直接训。

- Given chat JSONL，When `ftflow data inspect cs-bot --source raw`，Then 生成 `reports/profile.json`：字段、类型、缺失率、长度分位、token 估算、重复率、语言分布、候选 schema 与置信度。
- Given 10 万行且 ≤ 1 GB，When inspect，Then 10 秒内返回（本机 M4）。
- Given 1 GB 以上文件，When inspect，Then 走 DuckDB 流式扫描，峰值内存 < 1 GB。
- Given 无法解析，When inspect，Then 退出码 3，输出前 5 行错误位置。

#### US-DATA-003 字段映射与转换（P0）

**作为** 工程师，**我想** 把不同来源统一成三种训练 schema，**以便** 换模型不用改数据。

- Given `question/answer` 数据，When 配 `normalize.with: {schema: chat, field_map: {...}}`，Then 输出 `messages: [{role, content}]`，行数不变，坏行落 `rejects.jsonl` 并计数。
- Given 坏行率 > 5%，When build，Then 中止，退出码 5。

#### US-DATA-004 清洗与构建（P0）

**作为** 工程师，**我想** 用声明式步骤做去重、过滤、脱敏、划分，**以便** 清洗可版本化、可重跑。

- Given 含重复的数据，When 配 `dedupe: {method: exact_then_minhash, threshold: 0.9}`，Then 输出重复率与删除行数，`dataset.yaml` 记录每步参数。
- Given 同一 Spec 重跑且输入哈希未变，Then 命中缓存，秒级返回，产物哈希不变。
- Given 划分 0.9/0.05/0.05 与 seed 42，When 重跑，Then 三份文件逐字节一致。
- Given 数据超过 2 GB，When build，Then 走 DuckDB 流式，峰值内存 < 2 GB，不整表载入。

#### US-DATA-005 数据集版本与质量报告（P0）

**作为** 工程师，**我想** 每次构建产出不可变版本和一页结论，**以便** 实验能指回确切数据、也能判断值不值得训。

- Given 首次 build，When 完成，Then 生成 `datasets/processed/v001/` 与 `dataset.yaml`（父版本、步骤、参数、seed、工具版本、哈希、行数），并写 `reports/data_quality.json` 与 `summary.md`（≤ 40 行）。
- Given 已有 v001，When 改一条规则再 build，Then 生成 v002，v001 不变。
- Given 训练引用 v002，When v002 被删，Then 启动前 validate 报错。

#### US-DATA-006 模型与数据下载器（P0）

**作为** 工程师，**我想** 用同一个命令下载模型和数据集，**以便** 不记两套 API。

- Given `model.id: Qwen/Qwen2.5-0.5B-Instruct` 与 `source: modelscope`，When `ftflow pull cs-bot --model`，Then 下到 `cache/models/`，支持断点续传，重复执行校验后跳过。
- Given 一个 HTTP URL，When `ftflow pull cs-bot --url ...`，Then 下载并校验 sha256，不匹配则删除重下，退出码 4。
- Given 两个下载源都不可达，When pull，Then 报 `SOURCE_UNREACHABLE` 并给镜像地址，不留下半成品文件。

### 8.5 数据 Agent（AGENT）

Agent 属于平台控制面：它读工程、出提案、写审计，但运行在平台侧，生成工程里不嵌 agent、也不带 agent 配置。

#### US-AGENT-001 格式识别与 schema 建议（P0）

**作为** 工程师，**我想** 让 Agent 看完画像告诉我 schema 判断与问题，**以便** 少走弯路。

- Given `profile.json`，When ~~`ftflow agent data cs-bot --source raw --dry-run`~~ → `ftflow agent data cs-bot --dry-run`（2026-11-15，原因：按 ftflow --help 订正不可执行参数：agent data 只有 `--sources` 无 `--source`），Then 输出 `agent/proposals/cs-bot/schema-v1.yaml`：判断、置信度、证据（字段路径 + 样例）、待确认点。
- Given 无 LLM key，Then 走确定性规则，仍产出该文件，标 `mode: rule`。

#### US-AGENT-002 清洗策略生成（P0）

**作为** 工程师，**我想** 让 Agent 出一份可审阅的策略，**以便** 用 diff 评审而不是翻聊天记录。

- Given `profile.json` 与目标描述，When `ftflow agent data cs-bot --plan`，Then 生成 `agent/proposals/cs-bot/cleaning-v1.yaml`（步骤、参数、阈值、预期影响）与相对现有 pipeline 的 diff。
- Given 策略含删除步骤，Then 标 `requires_approval: true` 并给影响行数估算。
- 约束：Agent 只写 `agent/proposals/<name>/` 与 diff，不执行、不改 `datasets/`；产物不落在生成工程里。

#### US-AGENT-003 数据收集（P1）

**作为** 应用工程师，**我想** 让 Agent 按清单把数据拉齐并去重，**以便** 不用写下载脚本。

- Given 三个来源（本地目录、HTTP URL、ModelScope id），When `ftflow agent data cs-bot --collect`，Then 落 `datasets/source/<id>/`，写 `sources.lock` 与来源清单（含许可证字段）。
- Given 两来源内容重叠，When collect 完成，Then 报告跨来源重复率，不自动删除。
- Given 单次拉取 > 2 GB 或涉及付费 API，When 未加 `--approve`，Then 中止，退出码 6。

#### US-AGENT-004 审批与执行分离（P0）

**作为** 工程师，**我想** 让 Agent 出方案、我确认、Runtime 执行，**以便** 出错时知道是谁动的。

- Given 待执行 `proposals/cleaning-v1.yaml`，When `ftflow agent apply cs-bot cleaning-v1.yaml`，Then 打印动作与影响，要求交互确认（或 `--yes`）。
- Given 用户拒绝，Then 无数据变更，退出码 0，记审计。
- Given 执行完成，When 看 `agent/audit/cs-bot.jsonl`，Then 有提案 id、批准时间、命令、产物哈希。

### 8.6 配置（SPEC）

#### US-SPEC-001 Spec 与校验（P0）

**作为** 工程师，**我想** 用一份 YAML 描述工程，**以便** 进 git、可 review、可迁移。

- Given `project.yaml` 五段齐全，When `ftflow validate cs-bot`，Then 0 error；缺必填字段时报路径与示例。
- Given 只改 `training.backend`，When validate，Then 只报该后端不支持的能力项。

#### US-SPEC-002 Python SDK（P1）

**作为** 平台工程师，**我想** 在脚本里管理工程与运行，**以便** 接 CI。

- Given `from ftflow import Workspace; ws = Workspace.open(".")`，When `ws.project("cs-bot").run(smoke=True)`，Then 与 CLI 产出同一个 run 目录结构。
- 约束：SDK 只用于平台侧；生成物不依赖它。

### 8.7 执行（RUN）

#### US-RUN-001 运行工程（P0）

**作为** 工程师，**我想** 一条命令跑起来并自动建 run 目录，**以便** 每次运行都有身份证。

- Given 校验通过的工程，When `ftflow run cs-bot --smoke`，Then 建 `experiments/exp-001/`，写 `cmd.json`（命令、引擎版本、git hash、数据版本）与 `status.json`（queued → running）。
- Given 本机 MPS 与 0.5B，When 10 步冒烟，Then 退出码 0，`metrics.csv` 10 行，`artifacts/adapters/exp-001/` 存在。
- Given 已有 exp-001，When 再跑，Then 建 exp-002，不覆盖。

#### US-RUN-002 观测（P0）

**作为** 工程师，**我想** 看进度、loss、显存、错误，**以便** 判断要不要停。

- Given 正在跑的 run，When `ftflow status --json`，Then 输出阶段、步数、loss、lr、显存、ETA、最近错误。
- Given `ftflow logs exp-001 -f`，When 有新行，Then 5 秒内出现，不阻塞。
- Given 结束，When status，Then 终态 succeeded / failed，并给报告路径。

#### US-RUN-003 恢复（P1）

**作为** 工程师，**我想** 从中断处继续，**以便** 不浪费已跑步数。

- Given `checkpoint-100`，When `ftflow run cs-bot --resume exp-001`，Then 从 100 步继续，`cmd.json` 标 `resumed_from`。
- Given 改了 LoRA rank 再 resume，Then 拒绝，退出码 7，提示先 merge。

#### US-RUN-004 预检与诊断（P0）

**作为** 工程师，**我想** 起跑前知道环境够不够、失败后知道为什么，**以便** 不白等也不瞎猜。

- Given 无 GPU，When `ftflow run cs-bot --preflight`，Then 报 `NO_GPU`；`--allow-cpu` 可继续冒烟。
- Given OOM 失败，When 结束，Then `error.json` 含 `code: OOM`、峰值显存、建议（batch → N、cutoff_len → M），保留最近 checkpoint。
- Given 引擎版本不符，When preflight，Then 拒绝并给安装命令。

### 8.8 远程执行（REMOTE）

#### US-REMOTE-001 注册远程目标（P1）

**作为** 平台工程师，**我想** 把 GPU 机器注册成执行目标，**以便** 本机生成、远端训练。

- Given `ftflow target add gpu-01 --ssh user@host --gpu 1`，When `ftflow target list`，Then 显示目标、连通性、GPU 型号与显存。
- Given 目标不可达，When 添加，Then 保存但标 `unreachable`，退出码 13 仅在 `--check` 时返回。

#### US-REMOTE-002 远程派发与回传（P1）

**作为** 平台工程师，**我想** 一条命令把 run 派到远端并拿回产物，**以便** 不用手动 rsync。

- Given 已注册 gpu-01，When `ftflow run cs-bot --target gpu-01`，Then 在远端建同构目录、同步代码与数据版本、启动、心跳回传。
- Given 远端断连，When 超过 60 秒无心跳，Then 标 `lost`，本机保留最后日志，不重复启动。

### 8.9 批量对比（SWEEP）

#### US-SWEEP-001 定义并执行 sweep（P1）

**作为** 算法工程师，**我想** 一次跑多个模型与配方，**以便** 不用手动排队记结果。

- Given `ftflow sweep cs-bot --models A,B --recipes r1,r2`，Then 生成 4 个 run，按 GPU 锁串行执行，失败的 run 不阻塞其余。
- Given 中途 Ctrl-C，When 重跑同一条命令，Then 跳过已成功的组合，只补未完成的。
- Given 加 `--fail-fast`，When 任一组合失败，Then 立即停止其余组合并汇总原因；默认继续跑完。

#### US-SWEEP-002 对比报告（P1）

**作为** 算法工程师，**我想** 一张表看出哪个组合最好，**以便** 做选型决定。

- Given 4 个 run 完成，When `ftflow sweep report <id>`，Then 生成 markdown 表：模型、配方、关键指标、耗时、显存、是否推荐，并给一句话结论。
- Given 指标缺失，Then 标 `n/a`，不猜。

### 8.10 评测（EVAL）

#### US-EVAL-001 基座对比（P0）

**作为** 工程师，**我想** 自动对比微调前后，**以便** 证明这次训练有用。

- Given 已训 run 与 test 集，When ~~`ftflow eval cs-bot --run exp-001 --compare-with-base`~~ → `ftflow eval cs-bot --adapter artifacts/adapters/exp-001`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：eval 无 `--run` / `--compare-with-base`），Then 生成 `reports/evaluation.json`，含 loss / PPL、任务准确率与 F1、样本数、基座 vs 微调，并给 20 条抽样对照。
- Given 启用 `--judge`，When 配置了 key 且加了 `--approve`，Then 额外写 LLM Judge 评分；缺 key 或未批准时标 `skipped`，不阻断。
- Given 评测集与训练集重叠，Then 阻断并列出重叠样本 id，退出码 11。

#### US-EVAL-002 评测报告（P1）

**作为** 工程师，**我想** 把结果直接发给同事，**以便** 不用解释 JSON。

- Given `evaluation.json`，When ~~`ftflow report cs-bot --run exp-001`~~ → `ftflow report cs-bot`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：report 只收工程名），Then 生成 markdown（≤ 60 行）：结论、指标表、3 条失败样例。

### 8.11 推理服务（SERVE）

#### US-SERVE-001 生成并起推理服务（P0）

**作为** 应用工程师，**我想** 训完就能起一个 HTTP 服务验证效果，**以便** 不用另写一套推理代码。

- Given 训练完成，When ~~`ftflow serve cs-bot --run exp-001 --port 8000`~~ → `ftflow serve cs-bot --port 8000`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：serve 无 `--run`），Then 用生成的 `serve/app.py` 起 FastAPI，`GET /health` 返回 200。
- Given `POST /v1/chat/completions`，When 传一条消息，Then 返回补全，响应含 `model` 与 `usage`。
- Given 显存不足，When 起服，Then 报 `OOM_SERVE`，提示改用量化或 CPU，退出码 9。

### 8.12 交付与复用（DELIV / RECIPE）

#### US-DELIV-001 导出独立工程（P0）

**作为** 算法工程师，**我想** 把工程导出成干净目录，**以便** 交给别人或归档。

- Given 一个工程，When `ftflow export cs-bot --to ../cs-bot-standalone`，Then 复制工程文件与 `requirements.txt`，剔除平台状态与缓存，生成独立 README。
- Given 导出目录已存在，Then 拒绝，退出码 2，提示 `--force`。

#### US-RECIPE-001 存配方（P0）

**作为** 工程师，**我想** 把成功配置存成配方，**以便** 下个工程直接用。

- Given 成功的 run，When `ftflow recipe save cs-bot --run exp-001 --name qlora-qwen`，Then 生成 `recipes/qlora-qwen.yaml`，只含可移植字段（无绝对路径、无 run id）。
- Given 配方含 `{{model}}` 变量，When 在新工程 apply，Then 提示填值；未填则 validate 报错。

#### US-RECIPE-002 套用配方（P1）

**作为** 工程师，**我想** 一条命令套配方并覆盖少量字段，**以便** 复用但不失灵活。

- Given 两个工程，When `ftflow recipe apply cs-bot qlora-qwen --set model.id=Qwen/Qwen2.5-1.5B-Instruct`，Then 更新 `project.yaml` 的 training 段，其余不变。

### 8.13 后端（ADAPT）

#### US-ADAPT-001 后端能力声明（P0）

**作为** 工程师，**我想** 知道某个后端支持什么，**以便** 不配一个跑不了的组合。

- Given `ftflow backend list --json`，Then 输出每个 adapter 的 task / method / 精度 / 多卡 / 量化能力与版本。
- Given 选了不支持的组合（如 MPS 上的 8bit），When validate，Then 报 `UNSUPPORTED_COMBO` 并给候选。

#### US-ADAPT-002 第二后端接入（P1，v0.2）

**作为** 维护者，**我想** 加 Unsloth 只写 adapter，**以便** 抽象被真实检验。

- Given 新增 `adapters/unsloth`，When 跑同一套契约测试，Then 全绿，diff 不含 `core/`。
- Given 同一 Spec 切后端，When 运行，Then 目录结构与报告结构一致。

### 8.14 蒸馏（DISTILL）

教师 = 能产思考链的强模型（远程 API 或本地 OpenAI 兼容服务）。蒸馏只做序列级：教师给「思考 + 答案」文本，学生 SFT 学格式与推理路径。logits 级 KD 要教师同机，v0.1 不做。

#### US-DISTILL-001 配置教师与预算（P0）

**作为** 算法工程师，**我想** 在动手前知道这批数据要花多少钱，**以便** 不把预算烧在一次试跑上。

- Given `distill.teacher: {provider: deepseek, model: deepseek-reasoner}` 与 2000 条种子，When `ftflow distill plan --tokens-per-sample 1200`，Then 输出预估输入/输出 token、单价、总价与长度分位假设，不发起任何请求，退出码 0。
- Given 预估 > `distill.budget.usd`，When plan，Then 退出码 14，给出「减样本 / 换便宜教师 / 降 max_tokens」三条建议。
- Given 未设 `api_key_env` 指向的环境变量，When plan，Then 只报缺哪个变量，不打印密钥，退出码 2。

#### US-DISTILL-002 单条冒烟（P0）

**作为** 算法工程师，**我想** 先看 3 条样本再决定要不要批量跑，**以便** 早发现 prompt 与教师不匹配。

- Given 配好的教师，When `ftflow distill run --limit 3`，Then `distill/traces/v001.jsonl` 落 3 条，每条含 input、reasoning_content、content、tokens_in/out、cost、teacher_model、params_hash、prompt_version、trace_source、耗时。
- Given 教师返回的 reasoning_content 为空，Then `trace_source: none`，该条不进思考数据集；退出码 0，报告标降级条数。
- Given 一条请求超时 60 s，Then 重试 3 次（退避 1/4/16 s），仍失败标 failed 并继续下一条。

#### US-DISTILL-003 批量合成与断点续跑（P0）

**作为** 算法工程师，**我想** 中断后接着跑、不重复付费，**以便** 几千条量级也能安心执行。

- Given 2000 条种子与 `concurrency: 4`，When `distill run`，Then 按完成顺序追加写 traces，`distill status` 显示 done / failed / cached / 花费。
- Given 跑到 800 条中断，When 重跑，Then 已完成 800 条全部命中缓存、0 次重复计费，从中断处继续。
- Given 同一（输入, prompt 版本, 教师模型, 采样参数），When 重跑，Then 缓存命中率 100%，退出码 0。
- Given 教师持续 429 且 Retry-After > 300 s，When run，Then 暂停并提示换时段，退出码 15，不空转烧钱。

#### US-DISTILL-004 思考链捕获与降级（P0）

**作为** 算法工程师，**我想** 知道每条样本的思考链是原始的、摘要还是缺失，**以便** 训练数据不掺假。

- Given `thinking.capture: true` 且教师返回 reasoning_content，Then 原样落盘并记 `trace_source: raw`；只拿到摘要记 `summary`；都没有记 `none`。
- Given `finish_reason: length`，When 落盘，Then 标 `truncated: true`，默认不入选训练集。
- Given 数据集声明 `include_reasoning: true`，When build 时混入 trace_source=none 的样本，Then 剔除并在 `reports/distill.json` 计数。

#### US-DISTILL-005 质量闸门（P0）

**作为** 算法工程师，**我想** 用可执行验证与独立评委筛掉错答案，**以便** 学生不学错。

- Given 代码/数学任务带 `verify.type: executable`，When 判定，Then 每条 trace 带 `verdict: pass|fail|skip` 与证据（测试输出或答案比对）。
- Given `verify.judge.enabled: true`，When 用另一个模型按 rubric 打分，Then 落 `judge: {score, reason}`；judge 与 teacher 默认不是同一模型，相同则拒绝启用并给退出码 2。
- Given 通过率 < `verify.min_pass_rate`（默认 0.7），When run 结束，Then 退出码 5，报告按拒绝原因分组。
- Given 近重复 trace，When 过滤，Then 报告重复率与删除条数。

#### US-DISTILL-006 入库与入训（P0）

**作为** 算法工程师，**我想** 合成数据直接变成可训的数据版本，**以便** 不用手写转换脚本。

- Given 已通过的 traces，When `ftflow data build`，Then 生成 `datasets/processed/vNNN/`，schema 为 chat，assistant 消息带 `reasoning_content` 字段，`dataset.yaml` 记蒸馏来源版本与筛选条件。
- Given 生成训练脚本，When 渲染模板，Then 思考开关（如 LLaMA-Factory 的 `enable_thinking`）与数据是否含 CoT 一致；不含 CoT 的数据不得在 thinking 模式下训练。
- Given 学生基座不支持思考格式，When 选配方，Then 给警告，并给「只训答案」的降级配方。

#### US-DISTILL-007 在线蒸馏（P1，v0.2）

**作为** 算法工程师，**我想** 让学生按自己的分布采样、教师逐条批改，**以便** 补上离线数据覆盖不到的错法。

- Given 已训学生与教师，When `ftflow distill online --rounds 2 --samples 500`，Then 每轮：学生采样 → 教师打分/批改 → 按分数取 top-k → 生成下一轮数据 → 复训。
- Given 一轮结束，Then 落 `reports/online-r<NN>.json`：采样数、保留率、分数分布、复训前后评测差。
- Given 两轮无提升，Then 停止并给原因，不继续烧钱。

### 8.15 后台与工程管理（MGR）

后台任务 = 平台 supervisor 拉起的容器；supervisor 管拉起、心跳、重启与回收，终端关掉不影响。工程管理 = 每个工程一个 git 仓库，平台做 init、检查、tag 与归档。

#### US-MGR-001 一键后台启动（P0）

**作为** 工程师，**我想** 一条命令把训练丢到后台，**以便** 关掉终端去干别的。

- Given 校验通过且 `runtime.mode: container` 的工程与可用的 podman，When `ftflow run cs-bot --detach`，Then 2 秒内返回 run-id 与日志路径，容器在后台启动，`status.json` 进 running。
- Given 关掉终端或断 SSH，When 60 秒后查看，Then 任务仍在跑，心跳 10 秒内更新，`ftflow status` 能读到步数与 loss。
- Given 同一工程已有 run 在跑，When 再 `--detach`，Then 拒绝，退出码 17，提示先 `ftflow stop` 或等结束。
- Given podman 未安装或 machine 未启动，When run，Then 报 `NO_CONTAINER_RUNTIME` 并给安装/启动命令，退出码 16。

#### US-MGR-002 后台监督与状态（P0）

**作为** 工程师，**我想** 平台自己盯着后台任务，**以便** 不用另开 tmux。

- Given supervisor 在跑，When `ftflow daemon status`，Then 显示 supervisor PID、托管任务数、各任务容器 ID、最近心跳。
- Given 一个后台 run，When `ftflow logs exp-001 -f`，Then 5 秒内看到新行；When `ftflow stop exp-001`，Then 先 SIGTERM，10 秒未退再 SIGKILL，`status.json` 落 cancelled，保留最近 checkpoint。
- Given supervisor 被误杀，When `ftflow daemon start`，Then 扫 `state/` 重新接管：已在跑的容器不重启，只重新挂心跳。

#### US-MGR-003 自动重启与 Agent 诊断（P0）

**作为** 工程师，**我想** 夜里挂了自己能爬起来，**以便** 早上来看到的是结果不是尸体。

- Given 后台任务非零退出，When supervisor 捕获，Then 按 10/30/60 秒退避重启，最多 3 次，`recovery.json` 记每次退出码、日志摘要与动作。
- Given 日志显示 OOM，When 第 1 次重启前，Then 内置 agent 只在白名单内修：batch_size 减半、grad_accum 翻倍（保持等效 batch）、cutoff_len 降到上限内；每次改动写 before/after 与理由。
- Given 第 3 次仍失败，When 结束，Then 终态 failed，产 `diagnosis.md`（证据、结论、建议），不再重启。
- Given agent 想改方法、精度或换模型，Then 白名单外一律停下等审批，退出码 6，不擅自改。

#### US-MGR-004 工程列表与健康（P0）

**作为** 工程师，**我想** 一屏看完手上有哪些工程、哪些在跑、哪些坏了，**以便** 不用翻目录。

- Given 多个工程，When `ftflow project list`，Then 每行显示名称、阶段、最近 run 状态、磁盘占用、git 是否干净、最近提交时间。
- Given `ftflow project show cs-bot --json`，Then 输出 Spec 摘要、数据版本、最近 5 个 run、锁文件与引擎版本是否漂移、可用磁盘。
- Given 磁盘剩余 < 10 GB，When list，Then 该行标警告并给清理建议（cache / 旧 experiments）。

#### US-MGR-005 归档、恢复与 git 版本（P0）

**作为** 工程师，**我想** 工程像代码一样可回滚、可归档，**以便** 半年后还记得当时改了什么。

- Given `ftflow new`，When 生成工程，Then 自动 `git init` 并提交首个 commit；`.gitignore` 排除 datasets/、artifacts/、checkpoint；提交信息含生成器版本。
- Given 工程有未提交改动，When `project archive`，Then 先展示 diff；确认后打 tag `archive/<date>`，registry 标 archived，数据与实验不动。
- Given `project restore cs-bot archive/2026-11-03`，Then 只恢复代码与配置，数据版本按 `ftflow.lock` 校验，缺数据给拉取命令。
- Given 权重或大数据被 `git add`，Then pre-commit 拒绝，提示放 artifacts/ 或走内容寻址缓存。

#### US-MGR-006 容器化执行（P0）

**作为** 平台工程师，**我想** 训练跑在钉死版本的容器里，**以便** 换台机器结果不飘。

- Given Linux + NVIDIA，When `--container`，Then 用 digest 钉死的镜像，GPU 走 CDI（`--device nvidia.com/gpu=all`），rootless 运行。
- Given macOS M4，When `--container`，Then 明确提示容器内只有 CPU（MPS 不可透传），默认改用宿主模式跑 MPS 冒烟。
- Given 同一镜像 digest，When 两台机器跑同 Spec，Then Python 与引擎版本一致，差异只剩硬件。

### 8.16 远程部署（DEPLOY）

远端只跑训练运行时：容器 + 一个常驻 agent；控制面留在本机，经 SSH 隧道连 agent。本机离线时 agent 继续守任务，重连补事件。

#### US-DEPLOY-001 连接远程目标（P0）

**作为** 平台工程师，**我想** 用一把 key 把 GPU 机器接进来，**以便** 本机生成、远端训练。

- Given 主机与 SSH key，When `ftflow target add gpu-01 --ssh user@10.0.0.5 --jump bastion`，Then 首次连接展示主机指纹要求确认，通过后指纹写进 `targets/gpu-01.yaml`。
- Given 用密码登录，When 加 `--password-stdin`，Then 密码只进系统 keyring，不落盘、不进日志、不回显。
- Given 配了 ProxyJump，When `target test gpu-01`，Then 经跳板机连通并显示端到端延迟。
- Given 主机指纹变了，When 再连，Then 拒绝，提示 `--accept-new-host-key`，退出码 18。

#### US-DEPLOY-002 安装远端 agent（P0）

**作为** 平台工程师，**我想** 一条命令把 agent 装好并自启，**以便** 不用手工配 systemd。

- Given 可达的 Linux 主机，When `ftflow deploy gpu-01`，Then 预检 OS/架构/磁盘/GPU/容器运行时，把 `ftflow-agent` 装到 `~/.ftflow/agent/`，起 `systemd --user` 单元（无 systemd 回退 nohup + pid 文件）。
- Given 需要 sudo，Then 只允许白名单命令（装 podman、加载 CDI、写 systemd 单元），逐条展示并记录。
- Given agent 起来，When 控制面经 SSH 隧道探活，Then 返回版本、GPU、磁盘、镜像缓存，`targets/gpu-01.yaml` 标 ready。
- Given 远端已有旧版 agent，When deploy，Then 版本握手后升级，旧进程保留到新进程就绪。

#### US-DEPLOY-003 远程派发与回收（P0）

**作为** 平台工程师，**我想** 一条命令派到远端并自动拿回产物，**以便** 不手写 rsync。

- Given ready 的目标，When `ftflow run cs-bot --target gpu-01 --detach`，Then agent 校验并拉镜像、起容器、回传心跳与日志；本机关机 10 分钟后重连，任务仍在跑。
- Given 训练结束，When 回传，Then 按 manifest 拉 checkpoint / adapter / 日志并校验 sha256；缺失重传，不覆盖已有产物。
- Given 本机断网，When agent 检测心跳中断，Then 任务继续，事件本地排队；重连后补发，状态不丢。

#### US-DEPLOY-004 远端故障与回收（P0）

**作为** 平台工程师，**我想** 远端重启后能自动归位，**以便** 不用人工对账。

- Given 远端重启，When 控制面重连，Then agent 自启并扫描容器：已退出标终态，仍在跑则重新挂心跳。
- Given agent 失联 > 5 分钟，When 派发新任务，Then 拒绝并标 `degraded`，退出码 13。
- Given 任务取消，When `ftflow stop`，Then agent 先 SIGTERM 容器，超时再 kill，产物尽量回收。

### 8.17 本地界面（UI）

GUI 是控制面的一个客户端：`ftflow web` 起本地服务，React 只渲染 API 返回值。主路径全部可点，长尾参数收在「高级」折叠区，并给等价 CLI 命令。

#### US-UI-001 启动与访问（P0）

- Given `ftflow web --port 8787`，When 启动，Then 打印 URL；默认只绑 127.0.0.1，~~`--allow-remote` 才绑 0.0.0.0 并要求 token~~ → 非本机监听用 `--host 0.0.0.0 --token <token>`（2026-11-15，原因：按 ftflow --help 订正不可执行参数：web 只有 `--host` / `--port` / `--token` / `--static`，无 `--allow-remote`，也不自动生成一次性 token）。
- Given 打开首页，Then 首屏 2 秒内出现工程列表；未带 token 的请求返回 401。

#### US-UI-002 工程与数据（P0）

- Given 工程列表，When 点进工程，Then 看到阶段、Spec 摘要、数据版本、最近 run 与 git 状态。
- Given Data 页，When 点「画像」，Then 显示字段、长度与 token 分布、前 50 行预览；When 点「构建」，Then 生成新版本并刷新。
- Given 危险操作（覆盖版本、删除产物），Then 二次确认并显示影响范围。

#### US-UI-003 蒸馏台（P0）

- Given 教师配置表单，When 填完，Then 先跑 plan 显示预估成本，不调教师 API。
- Given 点「开始合成」，Then 进度按 done / failed / cached 更新，可暂停；trace 表按 raw / summary / none 过滤。
- Given 通过率低于阈值，Then 顶部告警并给拒绝原因分布。

#### US-UI-004 训练台（P0）

- Given 工程页，When 点「一键启动」，Then 等价于 `ftflow run --detach`，2 秒内出现 run 卡片。
- Given 运行中，Then 日志经 SSE 实时追加、loss 与显存折线每 5 秒刷新；重启记录与 `diagnosis.md` 可展开。
- Given 点「停止」，Then 二次确认后发 SIGTERM，状态变 cancelled。

#### US-UI-005 远程与交付（P0）

- Given Targets 页，When 点「添加目标」，Then 填 SSH 信息后可「测试连接」「安装 agent」，状态列显示 ready / degraded / unreachable。
- Given 工程页「导出」，Then 跑 `verify --standalone` 并逐条显示检查结果；「起服务」显示健康探活结果。

#### US-UI-006 命令预览与高级参数（P0）

- Given 任意操作按钮，When 展开「命令预览」，Then 显示等价 CLI 命令，可复制。
- Given 高级参数，Then 用 YAML 编辑器改，保存前做 schema 校验并显示 diff；前端不写业务规则，全部经 API。

## 9 关键旅程

### 9.1 入口 A：有数据

1. `ftflow init && cd .`
2. `ftflow new cs-bot --data ./raw.jsonl --goal "客服问答，中文，控显存"`
3. 看 `reports/generation.md` 与 `reports/profile.json`
4. `ftflow agent data cs-bot --plan` → `agent/proposals/cs-bot/cleaning-v1.yaml` + diff
5. 改两处阈值，`ftflow agent apply cs-bot cleaning-v1.yaml`
6. ~~`ftflow data build cs-bot`~~ → `ftflow run cs-bot`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：`data` 只有 `profile`，数据构建走 `run`）；产出 `datasets/processed/v001`
7. ~~`ftflow run cs-bot --smoke`~~ → `ftflow run cs-bot --container`（2026-11-15，原因：按 ftflow --help 订正不可执行参数：`run` 只有 `--detach` / `--container`）；真训用 `ftflow train cs-bot --target gpu-01`（`--target` 属 `train`）
8. `ftflow status --watch` / ~~`ftflow logs -f`~~ → `ftflow logs <job-id> -f`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：`job_id` 是必填位置参数）
9. ~~`ftflow eval cs-bot --run exp-001 --compare-with-base`~~ → `ftflow eval cs-bot --adapter artifacts/adapters/exp-001`（2026-11-15，原因：按 ftflow --help 订正不可执行命令）
10. ~~`ftflow serve cs-bot --run exp-001 --port 8000`~~ → `ftflow serve cs-bot --port 8000`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：serve 无 `--run`）
11. `ftflow export cs-bot --to ../cs-bot-standalone`
12. ~~`ftflow verify ../cs-bot-standalone --standalone`~~ → `ftflow verify cs-bot --standalone`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：`verify` 的 name 会拼成 `root/projects/name`，外部路径不是工程名）

### 9.2 入口 C：有代码

1. `ftflow import my-proj --from ./train.sh`
2. 检查生成的 `project.yaml`（模型、数据路径、超参是否解析正确）
3. `ftflow run my-proj --target gpu-01`
4. 得到统一 run 记录，再 `ftflow sweep` 或 `ftflow export`

### 9.3 入口 D：要对比

1. `ftflow sweep cs-bot --models Qwen2.5-0.5B,Qwen2.5-1.5B --recipes qlora-qwen,qlora-llama`
2. 串行执行，失败的组合继续
3. `ftflow sweep report <id>` → 对比表与推荐

### 9.4 入口 E：有教师

1. `ftflow distill plan --seeds ./seeds.jsonl --teacher deepseek-reasoner` → 预估 token 与花费，超预算直接退出码 14。
2. `ftflow distill run --limit 3` → 抽看 3 条思考链，确认 prompt 与格式。
3. `ftflow distill run` → 批量合成；中断后重跑只补未完成的。
4. `ftflow distill status` → 看 done / failed / cached / 花费 / 通过率。
5. `ftflow data build` → 剔除截断与无思考样本，生成 v001。
6. `ftflow run --smoke` → 学生 10 步 SFT，检查输出是否带思考段。
7. `ftflow eval` → 基座对比，报告单列格式合规率与思考链长度分布。

### 9.5 托管一条后台训练

1. `ftflow run cs-bot --detach` → 2 秒内拿 run-id；平台起容器、写心跳。
2. 关掉终端，`ftflow status` 仍然能看到步数与 loss；`ftflow daemon status` 看 supervisor。
3. 中途 OOM → supervisor 记一次 recovery，agent 把 batch 减半后重启，最多 3 次。
4. 3 次仍失败 → 终态 failed + `diagnosis.md`，不再烧机器。
5. `ftflow project archive cs-bot` → 打 tag、标归档；`project list` 里从默认视图收起。

### 9.6 远程一次训练，界面上点完

1. Targets 页「添加目标」填 `user@10.0.0.5`，测试连接，确认指纹。
2. 点「安装 agent」→ 预检、装包、起 systemd --user 单元，状态变 ready。
3. 工程页点「一键启动」，目标选 gpu-01 → 等价 `run --detach --target gpu-01`。
4. 训练台看日志与曲线；本机合盖，10 分钟后打开，任务仍在跑。
5. 结束点「导出」，verify 逐条过；产物已按 manifest 回传。

## 10 契约

### 10.1 Workspace 目录

```text
<workspace>/
  ftflow.yaml        # 执行目标、缓存路径、GPU 锁策略
  projects/          # 每个工程一个目录，各自是 git 仓库（不做 submodule）
  cache/             # 内容寻址：按输入哈希存数据集与中间产物
  registry/          # 模型与 adapter 登记
  runs/              # 平台侧 run 索引（工程内仍有一份）
  agent/             # 平台 Agent 产物：proposals/、audit/、snapshots/（不在生成工程里）
  state/             # supervisor 状态：pid、心跳、重启计数、容器 ID
  targets/           # 远程目标：ssh 配置、主机指纹、agent 版本、能力与状态
  images/            # 镜像引用与 digest 锁定（不存镜像层）
```

### 10.2 工程目录

见 §7。

### 10.3 project.yaml 最小示例

```yaml
apiVersion: ftflow/v1
kind: TrainingProject
metadata: {name: cs-bot, version: 0.1.0, generated_by: ftflow-0.1.0}
data:
  sources:
    - {id: raw, type: local, path: datasets/source/raw.jsonl}
  pipeline:
    - {id: inspect}
    - {id: normalize, with: {schema: chat, field_map: {question: user, answer: assistant}}}
    - {id: dedupe, with: {method: exact_then_minhash, threshold: 0.9}}
    - {id: quality_filter, with: {min_chars: 4, max_chars: 2048, language: zh}}
    - {id: split, with: {train: 0.9, valid: 0.05, test: 0.05, seed: 42}}
distill:
  enabled: true
  teacher:
    provider: deepseek            # 预设：deepseek / qwen / openai / vllm / ollama
    model: deepseek-reasoner
    base_url: ${DEEPSEEK_BASE_URL}
    api_key_env: DEEPSEEK_API_KEY
    params: {temperature: 0.7, top_p: 0.95, max_tokens: 8192}
  thinking: {capture: true, mode: full}       # full | answer_only
  tasks: {path: distill/tasks/seeds.jsonl, limit: 2000}
  budget: {usd: 20, tokens: 5000000, on_exceed: stop}
  concurrency: 4
  verify:
    executable: {enabled: true, timeout_s: 10}
    judge: {enabled: true, model: qwen-plus, rubric: correctness_then_format, threshold: 0.8, min_pass_rate: 0.7}
  output: {schema: chat, include_reasoning: true, max_cot_tokens: 4096}
runtime:
  mode: container                 # container | host（macOS MPS 冒烟用 host）
  engine: podman
  image: ftflow/trainer:llamafactory-0.9.2-cu121
  image_digest: sha256:...        # verify 校验实际运行镜像一致
  gpu: all                        # podman CDI
  restart: {max: 3, backoff_s: [10, 30, 60]}
  auto_fix: {enabled: true, whitelist: [reduce_batch, raise_grad_accum, lower_cutoff, retry_fetch, use_prev_checkpoint]}
model: {id: Qwen/Qwen2.5-0.5B-Instruct, source: modelscope}
training:
  steps:
    - {task: sft, method: qlora, backend: llamafactory}
  backend_options: {quantization: 4bit, cutoff_len: 1024}
  hyperparameters: {epochs: 1, lr: 1.0e-4, batch_size: 1, grad_accum: 8}
evaluation: {enabled: true, compare_with_base: true, metrics: [loss, perplexity, accuracy, f1], judge: {enabled: false}}
serve: {enabled: true, runtime: fastapi, max_batch_size: 1}
```

### 10.4 CLI 与退出码

| 命令 | 用途 |
| --- | --- |
| `ftflow init` | 建 workspace |
| `ftflow new / plan / import` | 三条生成路径 |
| `ftflow list / show / validate` | 管理与校验 |
| `ftflow data add / inspect / build` | 数据 |
| `ftflow distill plan / run / status / judge / online` | 教师蒸馏：估算、合成、监控、质量判定、在线轮次 |
| `ftflow agent data / apply` | Agent 提议与执行 |
| `ftflow run <proj> [--detach] [--container]` | 前台或后台执行 |
| `ftflow status / logs / stop / resume` | 观测与控制 |
| `ftflow daemon start / stop / status` | supervisor 管理 |
| `ftflow project list / show / archive / unarchive / restore` | 工程管理与 git 版本 |
| `ftflow eval / report` | 评测 |
| `ftflow serve` | 推理服务 |
| `ftflow sweep / sweep report` | 批量对比 |
| `ftflow recipe save / apply` | 配方 |
| `ftflow export / verify` | 交付与自检 |
| `ftflow target add / test / list / remove / plan / deploy / status` | 远程目标与 agent 安装 |
| `ftflow deploy / upgrade` | 远端 agent 安装与升级 |
| `ftflow web` | 本地 GUI |

所有命令支持 `--json`，输出 `{ok, code, message, hint, data}`。

| 退出码 | 含义 |
| --- | --- |
| 0 | 成功 |
| 2 | 配置或校验错误 |
| 3 | 数据解析失败 |
| 4 | 来源不可达 |
| 5 | 数据质量门未过 |
| 6 | 需要人工审批 |
| 7 | 恢复或兼容性错误 |
| 8 | 导出失败 |
| 9 | 运行失败（含 OOM） |
| 10 | 环境预检失败 |
| 11 | 泄漏 / 重叠阻断 |
| 12 | 生成物不满足独立运行契约 |
| 13 | 远程目标不可达 |
| 14 | 蒸馏预算超限 |
| 15 | 教师调用失败（重试耗尽或限流） |
| 16 | 容器运行时不可用（podman 未装或 machine 未启动） |
| 17 | 同工程已有 run 在跑（并发拒绝） |
| 18 | 远程部署或主机指纹校验失败 |

## 11 非功能需求

| # | 要求 | 判据 |
| --- | --- | --- |
| NFR-01 | 生成物可迁移 | 干净机器 + 三条命令跑通；无 `import ftflow` |
| NFR-02 | 可复现 | 同 Spec、同数据版本、同 seed、同硬件，两次指标差 < 1% |
| NFR-03 | 离线可用 | 除模型下载外不依赖公网；无 LLM key 时核心链路可用 |
| NFR-04 | 幂等 | 重复 `data build` 命中缓存，10 秒内返回，哈希不变；重复 `run` 建新 run 不覆盖 |
| NFR-05 | 结构化输出 | 所有命令 `--json` 可解析；错误含 code / message / hint |
| NFR-06 | 资源上限 | 0.5B QLoRA 冒烟在 24 GB MPS 上峰值 < 8 GB |
| NFR-07 | 性能 | 10 万行且 ≤ 1 GB 的 inspect < 10 s；1 GB 数据 build < 5 min；> 2 GB 走流式，峰值内存 < 2 GB |
| NFR-08 | 安全 | 密钥只从 env / `.env` 读；日志脱敏；远端只走 SSH |
| NFR-09 | 可观测 | 每个阶段一条事件，含时间、输入哈希、耗时、状态 |
| NFR-10 | 蒸馏成本可预估 | 同批数据上 plan 预估与实际 token 偏差 < 30%；超预算即停，不静默续跑 |
| NFR-11 | 蒸馏可续 | 中断后重跑，已完成样本 0 次重复调用；同键缓存命中 100% |
| NFR-12 | 限流友好 | 并发可配（默认 4）；429 遵守 Retry-After；重试 3 次后标失败不阻塞其它样本 |
| NFR-13 | 后台可脱离终端 | 关终端/断 SSH 后 60 秒仍 running；心跳 ≤ 10 秒 |
| NFR-14 | 重启有界 | 最多 3 次，退避 10/30/60 秒；第 3 次失败即终态 |
| NFR-15 | 工程可版本化 | 生成即 git init 并有首个 commit；数据与权重不入库 |
| NFR-16 | 前端无业务逻辑 | 前端只调 API；同一操作 CLI 与 GUI 结果一致（e2e 断言） |
| NFR-17 | 远程可离线续跑 | 本机关机 10 分钟重连，任务仍 running，事件不丢 |
| NFR-18 | 界面响应 | 首屏 < 2 秒；日志延迟 < 2 秒；点击后 2 秒内给反馈 |

## 12 异常与降级

| 场景 | 行为 | 退出码 |
| --- | --- | --- |
| 格式无法识别 | 给候选 schema 与置信度，不猜着跑 | 3 |
| 坏行率 > 5% | 中止，坏行落 `rejects.jsonl` | 5 |
| 无 GPU | 默认拒绝；`--allow-cpu` 仅冒烟 | 10 |
| OOM | 保留最近 checkpoint，给降参建议 | 9 |
| 引擎版本不符 | preflight 拒绝，给安装命令 | 10 |
| 断点与配置不兼容 | 拒绝 resume，提示 merge 后新训 | 7 |
| 评测集与训练集重叠 | 阻断导出与发布 | 11 |
| Agent 提议涉及删除 / 付费 / 大规模抓取 | 停下等审批 | 6 |
| 导出工程含平台依赖 | 拒绝导出 | 12 |
| 远端断连 | 标 lost，不重复启动 | 13 |
| 教师 429 / 5xx / 超时 | 退避重试 3 次；仍失败标 failed 继续；失败率 > 10% 中止 | 15 |
| 蒸馏预算超限 | 停止新请求，保留已完成样本与报告 | 14 |
| 教师不返回 reasoning_content | 标 trace_source=none，不进思考数据集 | 0（降级） |
| 教师输出被截断 | 标 truncated，默认不入选 | 0（降级） |
| judge 与 teacher 同模型 | 拒绝启用，提示换评委 | 2 |
| 容器运行时不可用 | 报 NO_CONTAINER_RUNTIME，给安装/启动命令 | 16 |
| 同工程并发 run | 拒绝，提示先 stop | 17 |
| 重启 3 次仍失败 | 终态 failed，出 diagnosis.md | 9 |
| agent 修复越界 | 停下等审批 | 6 |
| 权重/大数据被 git add | pre-commit 拒绝 | 2 |
| SSH 认证或指纹失败 | 拒绝连接，提示确认指纹或换 key | 18 |
| 远端 agent 版本不兼容 | 拒绝派发，给升级命令 | 18 |
| agent 失联 > 5 分钟 | 目标标 degraded，拒绝新任务 | 13 |
| GUI 端口被占用 | 报占用进程，建议换端口 | 2 |

## 13 里程碑

| 里程碑 | 内容 | 覆盖故事 | 出口判据 | 预估 |
| --- | --- | --- | --- | --- |
| M0 平台骨架 | init / list / validate / 生成器骨架 | WS-001, SPEC-001, GEN-001（骨架） | `new` 出目录，validate 全绿 | 3 天 |
| M1 生成物 | 薄脚本 + 数据管线 + 独立运行 | GEN-003, GEN-004, DATA-001…005 | 导出工程在干净 venv 跑通 | 1 周 |
| M2 执行与后台 | run / status / 预检 / 诊断 / supervisor / 容器 / 工程管理 | RUN-001…004, MGR-001…006, ADAPT-001 | 本机 0.5B 10 步；`--detach` 断终端不中断；重启 3 次策略生效；`project list` 可见 git 状态 | 2 周 |
| M3 评测服务 | eval / report / serve | EVAL-001, EVAL-002, SERVE-001 | 基座对比报告 + `/health` 200 | 1 周 |
| M4 接入与对比 | import / sweep / recipe | IMPORT-001, SWEEP-001, SWEEP-002, RECIPE-001, RECIPE-002 | 导入脚本可跑；2×1 对比报告 | 1 周 |
| M5 远程部署 | target / agent 安装 / 派发回传 | REMOTE-001/002, DEPLOY-001…004 | 一台远端装好 agent 并跑完一次训练 | 1.5 周 |
| M6 蒸馏·离线 | 教师配置 / 批量合成 / 缓存续跑 / 质量闸门 / 入训打包 | DISTILL-001…006 | 20 条合成 + 入训冒烟；成本报告可查 | 1 周 |
| M7 GUI | 本地 web：工程、数据、蒸馏、训练、远程与导出 | UI-001…006 | 主路径全部在页面上点通，e2e 通过 | 2 周 |
| M8 第二后端 | Unsloth adapter | ADAPT-002 | 契约测试双后端全绿 | v0.2 |
| M9 在线蒸馏 | 学生采样、教师批改、复训 | DISTILL-007 | 一轮在线蒸馏产出数据并完成复训 | v0.2 |

## 14 依赖与风险

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 生成物质量参差 | 用户改了还跑不通 | `verify --standalone` 进 CI；模板与契约测试 |
| LLaMA-Factory CLI 变动 | 生成的脚本失效 | 钉版本 + 只依赖 CLI + 契约测试 |
| MPS 缺算子 | 本机冒烟失败 | ~~只承诺 SFT + QLoRA 冒烟，不承诺性能~~ → 本机 macOS 只承诺 SFT + LoRA 冒烟（禁 QLoRA，见 `AGENTS.md §5.3 #6`），不承诺性能（2026-12-26） |
| 远程环境差异 | 远端跑不起来 | 远端预检与本地同一套 `--preflight` |
| 范围过大 | 交付延期 | 里程碑按故事切；M8 之后进 v0.2 |
| 生成物被手改后无法 re-generate | 覆盖用户改动 | 生成时记 hash，重生成给 diff 由用户合并 |
| 教师条款限制用输出训练 | 合规风险 | plan 时提示核对 ToS；企业场景只用自有或开源教师 |
| 蒸馏成本失控 | 账单超预期 | 预算硬闸 + 缓存 + 先跑 3 条冒烟再放量 |
| 教师版本漂移 | 数据不可复现 | 记 model / version / params_hash；缓存键含版本 |
| 蒸馏数据同质化 | 学生只会一种解法 | 多 prompt 模板与温度；在线蒸馏补学生分布 |
| 两引擎对 reasoning 字段支持不一 | 训练格式错 | M6 首日验证；不支持则模板渲染 `<think>` 段 |
| macOS 容器无 MPS | 本机容器冒烟只能 CPU | 默认宿主模式跑 MPS；容器只承诺 Linux + NVIDIA |
| Podman rootless + GPU CDI 配置差异 | 训练容器起不来 | preflight 检查 CDI 与驱动；给机器初始化脚本 |
| git 仓库混入权重 | 仓库膨胀、推送失败 | `.gitignore` + pre-commit 大小检查 |
| agent 自动修复改坏配置 | 越修越差 | 白名单 + before/after 留痕 + 3 次上限 |
| 远端环境差异（系统/驱动/podman 版本） | agent 装不上或容器起不来 | deploy 分层预检；给最小系统矩阵 |
| SSH 凭据泄露 | 安全事件 | key 优先；密码只进 keyring；token 600；agent 只绑 localhost |
| agent 与控制面版本错配 | 派发失败 | 版本握手，不兼容拒绝派发并给升级命令 |
| GUI 暴露到公网 | 未授权访问 | 默认 `--host 127.0.0.1`；非本机监听须 `--host 0.0.0.0 --token <token>` 并校验 token（~~`--allow-remote` 显式开启~~ 作废，2026-11-15，原因：按 ftflow --help 订正不可执行参数） |
| 前端复制业务规则 | 两端行为漂移 | 前端只渲染 API；e2e 对同一操作断言 CLI 与 GUI 结果一致 |

## 15 决策记录

| 议题 | 决定 | 理由 |
| --- | --- | --- |
| 产品形态 | 平台，不是单个训练项目 | 平台生成工程并托管执行，工程可独立运行 |
| 核心产物 | 可独立运行的训练工程 | 用户拥有代码，平台不锁定 |
| 生成代码粒度 | 薄封装脚本，调引擎 CLI/API | 不重写训练循环，跟引擎解耦 |
| 入口 | 五条：有数据 / 有目标 / 有代码 / 要对比 / 有教师 | 用户起点不同，A 与 E 为主路径 |
| 执行形态 | 本地控制面 + 本地/远程执行 | 单人可起，GPU 可外挂 |
| 产物边界 | 含推理服务模板 | 训完就能验效果，不用另写推理 |
| 入口顺序（v0.1） | CLI + Python SDK 先行 | 执行层先稳定，GUI 复用同一 Spec |
| 算法组合 | 方法串联 + 配方复用 | 先做扎实单段，`training.steps` 预留 |
| 后端顺序 | LLaMA-Factory 先，Unsloth 第二 | 先打通覆盖最广的引擎 |
| 主要用户 | 算法 / 应用工程师 | 会 Python、懂 LoRA |
| 大文件 | DuckDB 流式，不设 1 GB 上限 | 真业务数据不因体积被挡在门外 |
| 下载器 | ModelScope + HTTP 双实现 | 国内源快，HTTP 兜底 |
| 脚本调引擎 | subprocess 调 CLI | 与引擎版本解耦，日志直接透传 |
| 评测指标 | loss / PPL + 准确率 / F1 + 可选 LLM Judge | 通用指标打底，判分按需开 |
| sweep 失败 | 默认继续，`--fail-fast` 可切 | 矩阵完整性优先 |

| 蒸馏形态 | 离线合成为主，在线蒸馏 v0.2 | 离线可缓存可复现、成本可见；在线贵一个量级 |
| 思考数据 | 全量 CoT 一起训 | 用户要求学会思考模式；模板需正确渲染 |
| 教师接入 | OpenAI 兼容 + provider 预设 | 一套适配器覆盖 DeepSeek / Qwen / OpenAI / 本地 vLLM |
| 蒸馏入口 | 第五入口 + distill 子命令 | 成本与审批语义独立，数据仍进 data 管线 |
| 蒸馏闸门 | 预算 / 缓存续跑 / LLM Judge / 可执行验证 | 防烧钱与脏数据入训 |
| logits 级 KD | 不做 | 需教师同机，与远程 API 教师互斥 |
| 后台托管 | Podman 容器 + 平台 supervisor | 隔离与复现；rootless 不需要常驻 daemon；只支持 Podman |
| 一键入口 | `ftflow run --detach` | 同一条命令两种模式，不新增要记的命令 |
| 工程管理 | list / show / archive + 每工程 git 仓库 | 版本可追溯，归档不复制数据 |
| 失败重启 | 自动 3 次 + agent 白名单修复 | 夜里能自愈，越界停下问人 |
| Docker | 不支持（v0.1） | 用户指定 Podman；docker 兼容层 v0.2 再议 |
| GUI 排期 | v0.1（M7），本地 web | 用户要求所有功能一键管理；React 复用 Spec 与 API |
| SSH 部署对象 | 只部署训练运行时 | 控制面留本机，远端只跑容器与 agent |
| 远端托管 | 常驻 agent（systemd --user，回退 nohup） | 本机离线也能续跑，重连补事件 |
| 远程认证 | key + known_hosts；密码进 keyring；支持 ProxyJump；sudo 白名单 | 兼顾可用与最小权限 |
| GUI 覆盖 | 主路径全 GUI，长尾参数折叠 | 工期可控，不逼用户记命令 |

## 16 参考

- 历史产品设想文档（已归档移除，见 git 历史）：产品定位、三层架构、九段 DAG、三入口统一。
- `AGENTS.md`：分层与依赖、Agent 边界、审批门、训练红线。
- `vibe_coding/templates/agents-md-init`：文档纪律与四元组写法。
- `vibe_coding/templates/training-finetune`：训练/续训/评测的工程教训（LESSONS L1–L13）。
- 仓库内既有 spec / ADR：PRD v0.1（已归档移除，见 git 历史）。
- DeepSeek 思考模式（reasoning_content 与 thinking 开关）：https://api-docs.deepseek.com/guides/thinking_mode
- vLLM reasoning outputs（本地 OpenAI 兼容服务返回 reasoning_content）：https://docs.vllm.ai/en/stable/features/reasoning_outputs.html
- 阿里云百炼深度思考（enable_thinking / thinking_budget）：https://help.aliyun.com/zh/model-studio/deep-thinking
- Podman 文档（rootless、machine、CDI GPU）：https://podman.io/docs

## 17 已裁决问题（本轮对话框）

| # | 问题 | 裁决 | 落点 |
| --- | --- | --- | --- |
| Q1 | 数据 > 2 GB | DuckDB 流式，不设 1 GB 上限 | US-DATA-002/004, NFR-07 |
| Q2 | 模型下载 | ModelScope + HTTP 双实现 | US-DATA-006 |
| Q3 | 脚本调引擎 | subprocess 调 CLI | US-GEN-003, §15 |
| Q4 | 评测指标 | loss / PPL + 准确率 / F1 + 可选 LLM Judge | US-EVAL-001 |
| Q5 | sweep 失败 | 默认继续，`--fail-fast` 可切 | US-SWEEP-001 |
| Q6 | GUI 排期 | v0.1 做（M7），本地 web | §3.2, §13 |
| Q7 | 蒸馏形态 | 离线合成 + 在线蒸馏；离线 P0、在线 v0.2 | §5 E, US-DISTILL-001…007, §13 M6/M9 |
| Q8 | 思考数据入训 | 全量 CoT 一起训 | US-DISTILL-004/006 |
| Q9 | 教师接入 | OpenAI 兼容协议 + provider 预设 | US-DISTILL-001, §15 |
| Q10 | 蒸馏入口 | 第五入口「有教师」+ `distill` 子命令 | §5, §10.4 |
| Q11 | 蒸馏闸门 | 预算 / 缓存续跑 / LLM Judge / 可执行验证 | US-DISTILL-001/003/005 |
| Q12 | 后台托管方式 | Podman 容器 + 平台 supervisor 监控 | US-MGR-001/002/006, §15 |
| Q13 | 一键入口 | `ftflow run --detach` | US-MGR-001, §10.4 |
| Q14 | 工程管理范围 | 列表/健康、归档/恢复，版本用 git | US-MGR-004/005 |
| Q15 | 崩溃策略 | 自动重启 3 次 + agent 白名单修复 | US-MGR-003, NFR-14 |
| Q16 | SSH 部署对象 | 只部署训练运行时，控制面留本机 | US-DEPLOY-001/002, §15 |
| Q17 | 远端托管 | 常驻 agent（systemd --user，回退 nohup） | US-DEPLOY-002/004 |
| Q18 | GUI 形态 | `ftflow web` 本地 Web | US-UI-001, §15 |
| Q19 | GUI 覆盖 | v0.1 主路径全 GUI，高级参数折叠 | US-UI-002…006 |
| Q20 | 远程认证 | key + known_hosts、密码进 keyring、ProxyJump、sudo 白名单 | US-DEPLOY-001/002 |

遗留未决：M6 首日验证两个训练引擎对 `reasoning_content` 的字段支持（见 §14 风险）；不支持时改用模板渲染 `<think>` 段。
