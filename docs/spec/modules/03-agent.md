# 03 数据 Agent

| 项 | 取值 |
| --- | --- |
| 模块 | 03-agent |
| 故事 | US-AGENT-001、US-AGENT-002、US-AGENT-003、US-AGENT-004（4 个） |
| 里程碑 | M1–M2 |
| 代码 | `src/ftflow/agent/proposals.py`、`src/ftflow/agent/apply.py`、`src/ftflow/agent/collect.py`、`src/ftflow/core/profile.py`、`src/ftflow/cli/main.py` |
| 上游依赖 | 02 数据、00 平台 |
| 被谁依赖 | 02 数据（回写策略） |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

Agent 只做「看懂数据、给策略、收集数据、报审批」，执行永远是确定性 Runtime。

## 范围

- 含：schema 建议、清洗策略生成（可读 YAML）、数据收集计划、审批与执行分离。
- 不含：直接读写用户数据或起训练（由 Runtime 执行）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| 工具 | structured tools + schema 校验；无自由 shell |
| 产物 | `agent/proposals/<name>/*.yaml` 可 diff、可回滚；不写进生成工程 |
| 审批 | 不可逆 / 高成本动作走 §2.6 R4 |

## 验收

| 判据 | 证据 | 状态 |
| --- | --- | --- |
| M2 | 策略生成后可一键套用到 02 管线 | **已达成**：`ftflow agent apply <name> cleaning-v1.yaml` 确认后把提案步骤落进 Spec 的 `data.pipeline`，重渲染管线文件并跑一次数据构建 |
| 边界 | Agent 进程不持有训练或数据写进程（进程树） | 已达成：出提案是同步函数，不起进程、不联网、不调 LLM，只写 `agent/proposals/<name>/`；执行走 `runner.execute` 跑生成物里的 build_data.py |
| 审计 | 每次写有 approval/audit 记录 | **已达成**：`agent/audit/<name>.jsonl` 每行含提案 id、批准时间、命令、产物 sha256、快照路径；拒绝也记一行 |
| 收集 | 三类来源落 `datasets/source/<id>/`，来源清单含许可证，超成本退 6 | **已达成**：`ftflow agent data <name> --collect` 落文件、写 `sources.lock` 与 `datasets/source/manifest.yaml`、报跨来源重复率；> 2 GB 或付费来源无 `--approve` 退 6 且零落地 |

## 实现状态

| 故事 | 状态 | 落点 |
| --- | --- | --- |
| US-AGENT-001 格式识别与 schema 建议 | 已实现 | `ftflow agent data <name> --dry-run` → `agent/proposals/<name>/schema-v1.yaml`（`mode: rule`，置信度 + 证据 `源文件:行号#字段路径` + 待确认点） |
| US-AGENT-002 清洗策略生成 | 已实现 | `ftflow agent data <name> --plan` → `agent/proposals/<name>/cleaning-v1.yaml` + `.diff`（含删除类步骤则 `requires_approval: true` 并给影响行数估算） |
| US-AGENT-003 数据收集 | 已实现 | `ftflow agent data <name> --collect [--approve]`：按清单把本地目录 / HTTP URL / ModelScope id 收进 `datasets/source/<id>/`，写 `sources.lock` 与来源清单 `datasets/source/manifest.yaml`（含许可证），跨来源重复率写 `reports/collect.json` |
| US-AGENT-004 审批与执行分离 | 已实现 | `ftflow agent apply <name> <proposal> [--yes]`：打印动作与影响 → 人工确认（或 `--yes`）→ 快照旧 Spec/管线/数据集 → 改 Spec 与管线 → 跑构建 → 写审计；拒绝时无数据变更、退出码 0、同样记审计 |

**输入约定**：提案的唯一输入是数据画像 `reports/profile.json`（`ftflow new --data` 自动生成，或 `ftflow data profile <name>` 刷新）。画像读的是导入器归一后的 `datasets/source/raw.jsonl`，字段名是 `messages` / `messages[].content` / `messages[].role`。

**边界与代价**：token 数是 `cjk-aware (estimate)` 估算（CJK 1.5 chars/token、非 CJK 4.0 chars/token；画像里 `token_method` 写明），不是真 tokenizer；无 LLM 时固定走规则模式；提案带真实数据样例，因此 `agent/proposals/` 不入库（与 `datasets/` 同待遇）；提案里的去重参数只写 `build_data.py` 真正认的 `method: exact`，不编造 runtime 不支持的阈值。

**收集的边界与代价**：清单默认在 `datasets/source/collect.yaml`（只放来源元信息与许可证，不放数据），清单里的相对路径相对工程根解析；体积估不出来的来源（ModelScope）与付费来源都按高成本动作处理——没 `--approve` 就退 6，此时一个字节都不落地；跨来源重复率只报不删，删哪部分由人决定；ModelScope 走官方 `modelscope download`，本机未装该 CLI，真实拉取未实测（AGENTS §1.3）。收集不合并进 `datasets/source/raw.jsonl`——要进训练集再走 `ftflow import`。

**apply 的落点**：Spec 的 `data.pipeline` 是唯一事实源，`pipelines/data_pipeline.yaml` 只是它的渲染物——所以「套用到管线」是改 Spec 再重渲染，不是直接改那个 YAML。

## 用户故事（原文）

#### US-AGENT-001 格式识别与 schema 建议（P0）

**作为** 工程师，**我想** 让 Agent 看完画像告诉我 schema 判断与问题，**以便** 少走弯路。

- Given `profile.json`，When ~~`ftflow agent data cs-bot --source raw --dry-run`~~ → `ftflow agent data cs-bot --dry-run`（2026-11-15，原因：按 ftflow --help 订正不可执行参数：agent data 只有 `--sources` 无 `--source`），Then 输出 `agent/proposals/cs-bot/schema-v1.yaml`：判断、置信度、证据（字段路径 + 样例）、待确认点。
- Given 无 LLM key，Then 走确定性规则，仍产出该文件，标 `mode: rule`。

#### US-AGENT-002 清洗策略生成（P0）

**作为** 工程师，**我想** 让 Agent 出一份可审阅的策略，**以便** 用 diff 评审而不是翻聊天记录。

- Given `profile.json` 与目标描述，When `ftflow agent data cs-bot --plan`，Then 生成 `agent/proposals/cs-bot/cleaning-v1.yaml`（步骤、参数、阈值、预期影响）与相对现有 pipeline 的 diff。
- Given 策略含删除步骤，Then 标 `requires_approval: true` 并给影响行数估算。
- 约束：Agent 只写 `agent/proposals/<name>/` 与 diff，不执行、不改 `datasets/`，不写生成工程。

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

## 风险

- Agent 结论无证据 → 必须引用画像/日志路径（AGENTS §3.5#5）。
