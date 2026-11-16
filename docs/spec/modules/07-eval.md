# 07 评测、对比、服务与导出

| 项 | 取值 |
| --- | --- |
| 模块 | 07-eval |
| 故事 | US-EVAL-001、US-EVAL-002、US-SWEEP-001、US-SWEEP-002、US-SERVE-001、US-DELIV-001（6 个） |
| 里程碑 | M3（1 周）/ M4（SWEEP） |
| 代码 | `runtime/eval/` `runtime/serve/` `core/deliver/` |
| 上游依赖 | 04 执行、05 后端 |
| 被谁依赖 | 10 GUI |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

训练完能回答「比基座好多少、下一步试什么、怎么交出去」。

## 范围

- 含：基座对比、评测报告（可选 LLM Judge）、sweep 2×1 与对比表、FastAPI 推理服务、导出独立工程。
- 不含：多方法串联（05）；在线蒸馏（08）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| CLI | `ftflow eval` / `report` / `sweep` / `serve` / `export` |
| 契约 | 评测走服务化 API，不解析 CLI stdout；报告 JSON 落 `reports/` |
| sweep | 整轮持有工程锁与 GPU 锁（AGENTS R6）；每个组合一个 run 目录与一个任务（`ftflow status` 可见、`ftflow logs <job-id>` 可读），落 `recipe.yaml`、`cmd.json`、`summary.json`、`result.json`；对比表含显存列（US-SWEEP-002）；模型 id 先解析本地快照，解析不到保留 id |
| 退出码 | 运行失败（含 OOM）9；导出失败 8；生成物不满足独立运行契约 12；sweep 方法预检不过 10；同工程并发 17 |

## 验收

| 判据 | 证据 |
| --- | --- |
| M3 | 基座对比报告 + `/health` 200（§13） |
| M4 | 2×1 对比报告可读（§13） |
| 导出 | `verify --standalone` 退出码 0 |

## 用户故事（原文）

#### US-EVAL-001 基座对比（P0）

**作为** 工程师，**我想** 自动对比微调前后，**以便** 证明这次训练有用。

- Given 已训 run 与 test 集，When ~~`ftflow eval cs-bot --run exp-001 --compare-with-base`~~ → `ftflow eval cs-bot --adapter artifacts/adapters/exp-001`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：eval 无 `--run` / `--compare-with-base`），Then 生成 `reports/evaluation.json`，含 loss / PPL、任务准确率与 F1、样本数、基座 vs 微调，并给 20 条抽样对照。
- Given 启用 `--judge`，When 配置了 key 且加了 `--approve`，Then 额外写 LLM Judge 评分；缺 key 或未批准时标 `skipped`，不阻断。
- Given 评测集与训练集重叠，Then 阻断并列出重叠样本 id，退出码 11。

#### US-EVAL-002 评测报告（P1）

**作为** 工程师，**我想** 把结果直接发给同事，**以便** 不用解释 JSON。

- Given `evaluation.json`，When ~~`ftflow report cs-bot --run exp-001`~~ → `ftflow report cs-bot`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：report 只收工程名），Then 生成 markdown（≤ 60 行）：结论、指标表、3 条失败样例。

#### US-SWEEP-001 定义并执行 sweep（P1）

**作为** 算法工程师，**我想** 一次跑多个模型与配方，**以便** 不用手动排队记结果。

- Given `ftflow sweep cs-bot --models A,B --recipes r1,r2`，Then 生成 4 个 run，按 GPU 锁串行执行，失败的 run 不阻塞其余。
- Given 中途 Ctrl-C，When 重跑同一条命令，Then 跳过已成功的组合，只补未完成的。
- Given 加 `--fail-fast`，When 任一组合失败，Then 立即停止其余组合并汇总原因；默认继续跑完。

#### US-SWEEP-002 对比报告（P1）

**作为** 算法工程师，**我想** 一张表看出哪个组合最好，**以便** 做选型决定。

- Given 4 个 run 完成，When `ftflow sweep report <id>`，Then 生成 markdown 表：模型、配方、关键指标、耗时、显存、是否推荐，并给一句话结论。
- Given 指标缺失，Then 标 `n/a`，不猜。

#### US-SERVE-001 生成并起推理服务（P0）

**作为** 应用工程师，**我想** 训完就能起一个 HTTP 服务验证效果，**以便** 不用另写一套推理代码。

- Given 训练完成，When ~~`ftflow serve cs-bot --run exp-001 --port 8000`~~ → `ftflow serve cs-bot --port 8000`（2026-11-15，原因：按 ftflow --help 订正不可执行命令：serve 无 `--run`），Then 用生成的 `serve/app.py` 起 FastAPI，`GET /health` 返回 200。
- Given `POST /v1/chat/completions`，When 传一条消息，Then 返回补全，响应含 `model` 与 `usage`。
- Given 显存不足，When 起服，Then 报 `OOM_SERVE`，提示改用量化或 CPU，退出码 9。

#### US-DELIV-001 导出独立工程（P0）

**作为** 算法工程师，**我想** 把工程导出成干净目录，**以便** 交给别人或归档。

- Given 一个工程，When `ftflow export cs-bot --to ../cs-bot-standalone`，Then 复制工程文件与 `requirements.txt`，剔除平台状态与缓存，生成独立 README。
- Given 导出目录已存在，Then 拒绝，退出码 2，提示 `--force`。

## 风险

- 评测口径随代码改 → 指标与阈值写进报告元数据。
