# 04 执行与观测

| 项 | 取值 |
| --- | --- |
| 模块 | 04-runtime |
| 故事 | US-RUN-001、US-RUN-002、US-RUN-003、US-RUN-004（4 个） |
| 里程碑 | M2（2 周，与 06 同批） |
| 代码 | `runtime/` `core/jobs/` |
| 上游依赖 | 00 平台、05 后端 |
| 被谁依赖 | 06 后台、09 远程、10 GUI |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

把工程跑起来并看得见：preflight、启动、指标与日志、断点恢复、失败诊断。

## 范围

- 含：本机执行、status/logs/metrics、resume、preflight 与错误分类。
- 不含：常驻守护（06）、远端派发（09）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| CLI | `ftflow run` / `status` / `logs` / `metrics` / `diagnose`；训练侧 `ftflow train [--preflight] [--allow-cpu]` |
| 事件 | Job 状态机 queued→running→succeeded/failed/cancelled；failed 只人工 retry |
| 契约 | 命令凭证（命令+版本+git hash）落盘 |

## 验收

| 判据 | 证据 |
| --- | --- |
| M2 | 本机 0.5B 跑 10 步（§13） |
| 恢复 | resume 不改超参，从最新 checkpoint 起；模型解析成本地快照路径不算改配置（模型 id 真变了仍拒，退 7） |
| 观测 | `ftflow status --json` 与 API 的 job 载荷都带 `metrics`：阶段、步数、loss、lr、epoch、grad_norm、已跑秒数、ETA 与显存 MiB（**已达成**：指标从引擎日志的指标行解析，显存由训练期间采样 `nvidia-smi` 取整卡峰值，CLI 与 API 同一套口径）；查不到就缺该字段，不猜 |
| 预检 | 起跑前查三件事：方法（qlora 缺 bitsandbytes 退 10，提示 `--method lora`）、引擎（版本与 `ftflow.lock` 不符就拒并给 `pip install` 命令；没装引擎报 `NO_ENGINE`）、GPU（没有加速器报 `NO_GPU`，`--allow-cpu` 可只做 CPU 冒烟）（**已达成**：`ftflow train <name> --preflight` 只检查不起跑，全过退 0、不过退 10；起跑时同一套预检自动跑，sweep 整轮也查一次） |
| 诊断 | 训练失败落 run 目录的 `error.json`：`code`（OOM / ENGINE_ERROR）、峰值显存、调参建议（batch_size / cutoff_len）、最近 checkpoint；命令行与 sweep 报告都直接给出诊断（**已达成**） |

## 用户故事（原文）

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

> 口径说明：PRD 写的 `ftflow run <name> --preflight` 在本平台是 `ftflow train <name> --preflight`——本平台的 `run` 是数据构建，预检属于训练（模块 04）。

## 风险

- 训练进程被 Agent 持有 → 只经 Worker 起，控制面收事件。
