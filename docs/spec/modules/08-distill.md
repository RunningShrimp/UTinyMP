# 08 蒸馏

| 项 | 取值 |
| --- | --- |
| 模块 | 08-distill |
| 故事 | US-DISTILL-001、US-DISTILL-002、US-DISTILL-003、US-DISTILL-004、US-DISTILL-005、US-DISTILL-006、US-DISTILL-007（7 个） |
| 里程碑 | M6（1 周）/ M9（在线，v0.2） |
| 代码 | `runtime/distill/` `agent/` |
| 上游依赖 | 02 数据、00 平台 |
| 被谁依赖 | 02 数据（产出数据集）、07 评测 |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

用远程强模型教师造思考链数据，成本可控、可续跑、可追溯，产出能直接入训。

## 范围

- 含：教师与预算、单条冒烟、批量合成与断点续跑、CoT 三态、质量闸门、入训打包；v0.2 在线蒸馏。
- 不含：logits 级 KD（要教师同机，v0.1 不做）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| CLI | `ftflow distill plan|run|report` |
| 契约 | `distill/` 目录；缓存键含教师版本；`trace_source=raw|summary|none` |
| 退出码 | 预算超限 14；教师调用失败 15；质量门未过 5；需要人工审批 6 |

## 验收

| 判据 | 证据 | 状态 |
| --- | --- | --- |
| M6 | 20 条合成 + 入训冒烟；成本报告可查（§13） | 已达成（2026-11-05）：MiniMax Anthropic 端点真机 20 条 → done=20 / truncated=3 / cached=2，token 入 2363 出 11487；`build --to-training` 产 17 行、validated 15/1/1；LLaMA-Factory 2 步冒烟 exit=0、train_loss 3.863（`experiments/exp-002`）。测试 34 个用例 |
| 续跑 | 断点后重跑不重复计费 | 已达成：缓存键 = 输入 + prompt 版本 + 教师模型 + 采样参数；重跑 `cached=3`、0 次教师调用 |
| M6 首日 | 验证 LLaMA-Factory 对 reasoning 字段的支持 | 已验证（2026-11-05）：sharegpt 把思考包成 `<think>…</think>` 放在 assistant 内容里，2 步训练正常收敛；LLaMA-Factory 原生的 `reasoning_content` 独立字段未验证，当前不依赖 |

## 实现状态（2026-11-05）

| 故事 | 状态 | 位置 |
| --- | --- | --- |
| US-DISTILL-001 配置教师与预算 | 已实现 | `src/ftflow/runtime/distill.py` 的 `estimate` / `load_teacher`；单价表带来源与核验日期，可被 teacher.yaml 覆盖 |
| US-DISTILL-002 单条冒烟 | 已实现 | `run(limit=N)`；退避 1/4/16 s，超时标失败继续下一条 |
| US-DISTILL-003 批量合成与断点续跑 | 已实现 | 缓存续跑、`status` 不发网络请求、429 遵守 Retry-After（>300 s 退 15） |
| US-DISTILL-004 思考链捕获与降级 | 已实现 | `trace_source` = raw/summary/none；`truncated` 默认不入选 |
| US-DISTILL-005 质量闸门 | 已实现 | 可执行验证 + 独立评委（judge 与 teacher 同模型拒绝启用，退 2）；通过率不足退 5 |
| US-DISTILL-006 入库与入训 | 已实现 | `package_dataset` 产出 `datasets/processed/vNNN/dataset.jsonl` + `dataset.yaml`；`--to-training` 另写 `datasets/validated/{train,valid,test}.jsonl` + sharegpt `dataset_info.json` |
| US-DISTILL-007 在线蒸馏 | 未实现 | v0.2 / M9 |

CLI：`ftflow distill plan|run|status|report|build [--to-training]`（退出码 0/2/5/6/14/15）。
教师配置在生成工程的 `distill/teacher.yaml`；只写环境变量名，绝不写真实密钥。
无 key 时用 `--fixture <录制的 JSONL>` 回放，判据与真机一致。

冒烟命令（AGENTS §1.2）：先把 `distill/teacher.yaml` 的 `provider` 改成 `ollama`
（本地教师无 key 也能估），再 `distill plan` / `run --limit 3 --fixture <JSONL>` /
`status` / `build --version v001`。模板自带 2 条种子，重跑的缓存命中数是 `cached=2`。

## 用户故事（原文）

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

## 风险

- 教师条款禁训 → plan 阶段提示核对 ToS；企业只用自有/开源教师。
