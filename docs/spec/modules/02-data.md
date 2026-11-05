# 02 数据管线

| 项 | 取值 |
| --- | --- |
| 模块 | 02-data |
| 故事 | US-DATA-001、US-DATA-002、US-DATA-003、US-DATA-004、US-DATA-005、US-DATA-006（6 个） |
| 里程碑 | M1（1 周） |
| 代码 | `runtime/data/` `core/pipeline/` |
| 上游依赖 | 00 平台 |
| 被谁依赖 | 03 Agent、08 蒸馏、07 评测 |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

从一份原始数据走到可用、可追溯、可复现的版本：登记 → 画像 → 映射 → 清洗 → 版本与质量报告；外加模型与数据下载器。

## 范围

- 含：来源登记、格式识别、字段映射、去重与过滤、不可变版本、质量报告、DuckDB 流式、ModelScope/HTTP 下载。
- 不含：策略怎么来（03 Agent）；清洗后怎么训（04 执行、05 后端）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| CLI | `ftflow data register|inspect|map|build|report|pull`；本平台的数据构建入口是 `ftflow run`（PRD 的 `ftflow data build`） |
| 契约 | `datasets/{source,processed,validated}/` + `dataset.yaml`；快照不可变 |
| 退出码 | 数据解析失败 3；来源不可达 4；质量门未过 5；配置错误 2 |

## 验收

| 判据 | 证据 |
| --- | --- |
| M1 | DATA-001…005 跑通，生成质量报告（§13） |
| 流式 | 大文件不整表入内存，DuckDB 外部排序 |
| 可追溯 | 每版记输入版本/参数/哈希（**已达成**：每次 `ftflow run` 产出不可变的 `datasets/processed/vNNN/`（splits + `dataset.yaml`：父版本、步骤、参数、seed、工具版本、哈希、行数）并同步到 `datasets/validated/` 作训练入口；同一输入与同一参数重跑命中缓存、产物哈希不变；改了输入出 v002，v001 原样不动；`reports/summary.md` 是一页结论（≤40 行）；数据版本记进 `cmd.json`；版本目录被删时 `ftflow validate` 报错） |
| 模型 | 模型 id 在起跑前解析到本地快照（平台 pull 缓存、modelscope/hf 缓存），解析结果写进实验目录的配方副本与命令凭证；`ftflow pull <name> --model` 已实现（下到 `<workspace>/cache/models/`，重复执行校验后跳过）；**HTTP 直链 `--url` 与 hf 源未实现**（本地没有就让引擎自己下载） |

## 用户故事（原文）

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

> 口径说明：本平台的数据构建是 `ftflow run <name>`（PRD 的 `ftflow data build`）；数据版本记在 `reports/data_quality.json` 的 `version` 字段，`ftflow validate` 据此查版本目录还在不在。

#### US-DATA-006 模型与数据下载器（P0）

**作为** 工程师，**我想** 用同一个命令下载模型和数据集，**以便** 不记两套 API。

- Given `model.id: Qwen/Qwen2.5-0.5B-Instruct` 与 `source: modelscope`，When `ftflow pull cs-bot --model`，Then 下到 `cache/models/`，支持断点续传，重复执行校验后跳过。
- Given 一个 HTTP URL，When `ftflow pull cs-bot --url ...`，Then 下载并校验 sha256，不匹配则删除重下，退出码 4。
- Given 两个下载源都不可达，When pull，Then 报 `SOURCE_UNREACHABLE` 并给镜像地址，不留下半成品文件。

## 风险

- 画像指标口径漂移 → 指标定义写进 dataset.yaml，不散在代码。
