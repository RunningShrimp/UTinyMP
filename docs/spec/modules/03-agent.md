# 03 数据 Agent

| 项 | 取值 |
| --- | --- |
| 模块 | 03-agent |
| 故事 | US-AGENT-001、US-AGENT-002、US-AGENT-003、US-AGENT-004（4 个） |
| 里程碑 | M1–M2 |
| 代码 | `agent/` |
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
| 产物 | `proposals/*.yaml` 可 diff、可回滚 |
| 审批 | 不可逆 / 高成本动作走 §2.6 R4 |

## 验收

| 判据 | 证据 |
| --- | --- |
| M2 | 策略生成后可一键套用到 02 管线 |
| 边界 | Agent 进程不持有训练或数据写进程（进程树） |
| 审计 | 每次写有 approval/audit 记录 |

## 用户故事（原文）

#### US-AGENT-001 格式识别与 schema 建议（P0）

**作为** 工程师，**我想** 让 Agent 看完画像告诉我 schema 判断与问题，**以便** 少走弯路。

- Given `profile.json`，When `ftflow agent data cs-bot --source raw --dry-run`，Then 输出 `proposals/schema-v1.yaml`：判断、置信度、证据（字段路径 + 样例）、待确认点。
- Given 无 LLM key，Then 走确定性规则，仍产出该文件，标 `mode: rule`。

#### US-AGENT-002 清洗策略生成（P0）

**作为** 工程师，**我想** 让 Agent 出一份可审阅的策略，**以便** 用 diff 评审而不是翻聊天记录。

- Given `profile.json` 与目标描述，When `ftflow agent data cs-bot --plan`，Then 生成 `proposals/cleaning-v1.yaml`（步骤、参数、阈值、预期影响）与相对现有 pipeline 的 diff。
- Given 策略含删除步骤，Then 标 `requires_approval: true` 并给影响行数估算。
- 约束：Agent 只写 `proposals/` 与 diff，不执行、不改 `datasets/`。

#### US-AGENT-003 数据收集（P1）

**作为** 应用工程师，**我想** 让 Agent 按清单把数据拉齐并去重，**以便** 不用写下载脚本。

- Given 三个来源（本地目录、HTTP URL、ModelScope id），When `ftflow agent data cs-bot --collect`，Then 落 `datasets/source/<id>/`，写 `sources.lock` 与来源清单（含许可证字段）。
- Given 两来源内容重叠，When collect 完成，Then 报告跨来源重复率，不自动删除。
- Given 单次拉取 > 2 GB 或涉及付费 API，When 未加 `--approve`，Then 中止，退出码 6。

#### US-AGENT-004 审批与执行分离（P0）

**作为** 工程师，**我想** 让 Agent 出方案、我确认、Runtime 执行，**以便** 出错时知道是谁动的。

- Given 待执行 `proposals/cleaning-v1.yaml`，When `ftflow agent apply cs-bot proposals/cleaning-v1.yaml`，Then 打印动作与影响，要求交互确认（或 `--yes`）。
- Given 用户拒绝，Then 无数据变更，退出码 0，记审计。
- Given 执行完成，When 看 `experiments/agent/audit.jsonl`，Then 有提案 id、批准时间、命令、产物哈希。

## 风险

- Agent 结论无证据 → 必须引用画像/日志路径（AGENTS §3.5#5）。
