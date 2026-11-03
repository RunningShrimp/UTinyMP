# 05 配方与训练后端

| 项 | 取值 |
| --- | --- |
| 模块 | 05-backends |
| 故事 | US-RECIPE-001、US-RECIPE-002、US-ADAPT-001、US-ADAPT-002（4 个） |
| 里程碑 | M2（ADAPT-001）/ M4（RECIPE）/ M8（ADAPT-002） |
| 代码 | `adapters/` `recipes/` |
| 上游依赖 | 00 平台 |
| 被谁依赖 | 04 执行、01 生成、07 评测 |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

训练引擎可替换：能力声明决定选谁，配方可复用，adapter 只做薄封装。

## 范围

- 含：能力声明与选择器、recipe 存取、LLaMA-Factory CLI 适配、Unsloth 第二后端（v0.2）。
- 不含：多方法串联执行（Spec 预留 `training.steps`，v0.1 只跑一段）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| CLI | `ftflow recipe save|use`；后端选择由 `backend.strategy` 决定 |
| 契约 | 固定版本 CLI + 独立进程；参数走 `backend_options` |
| 退出码 | 能力不匹配按兼容性错误 7 返回候选与原因；不支持的 task/method 在 Spec 校验阶段拦下（2） |

## 验收

| 判据 | 证据 |
| --- | --- |
| M2 | ADAPT-001 能力声明可查询（§13） |
| M8 | 契约测试双后端全绿 |
| 升级 | 先跑契约测试与冒烟再升版本串 |

## 用户故事（原文）

#### US-RECIPE-001 存配方（P0）

**作为** 工程师，**我想** 把成功配置存成配方，**以便** 下个工程直接用。

- Given 成功的 run，When `ftflow recipe save cs-bot --run exp-001 --name qlora-qwen`，Then 生成 `recipes/qlora-qwen.yaml`，只含可移植字段（无绝对路径、无 run id）。
- Given 配方含 `{{model}}` 变量，When 在新工程 apply，Then 提示填值；未填则 validate 报错。

#### US-RECIPE-002 套用配方（P1）

**作为** 工程师，**我想** 一条命令套配方并覆盖少量字段，**以便** 复用但不失灵活。

- Given 两个工程，When `ftflow recipe apply cs-bot qlora-qwen --set model.id=Qwen/Qwen2.5-1.5B-Instruct`，Then 更新 `project.yaml` 的 training 段，其余不变。

#### US-ADAPT-001 后端能力声明（P0）

**作为** 工程师，**我想** 知道某个后端支持什么，**以便** 不配一个跑不了的组合。

- Given `ftflow backend list --json`，Then 输出每个 adapter 的 task / method / 精度 / 多卡 / 量化能力与版本。
- Given 选了不支持的组合（如 MPS 上的 8bit），When validate，Then 报 `UNSUPPORTED_COMBO` 并给候选。

#### US-ADAPT-002 第二后端接入（P1，v0.2）

**作为** 维护者，**我想** 加 Unsloth 只写 adapter，**以便** 抽象被真实检验。

- Given 新增 `adapters/unsloth`，When 跑同一套契约测试，Then 全绿，diff 不含 `core/`。
- Given 同一 Spec 切后端，When 运行，Then 目录结构与报告结构一致。

## 风险

- 依赖引擎内部 API → 只调 CLI，版本写进 lock 与镜像。
