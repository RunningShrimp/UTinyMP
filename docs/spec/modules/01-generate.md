# 01 工程生成与导入

| 项 | 取值 |
| --- | --- |
| 模块 | 01-generate |
| 故事 | US-GEN-001、US-GEN-002、US-GEN-003、US-GEN-004、US-IMPORT-001（5 个） |
| 里程碑 | M1（1 周）/ M4（IMPORT） |
| 代码 | `core/generator/` `templates/` |
| 上游依赖 | 00 平台 |
| 被谁依赖 | 02 数据、05 后端、10 GUI |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

平台的交付物是「能脱离平台独立跑的工程」。生成器负责骨架、薄封装脚本、自检；导入负责接管已有脚本。

## 范围

- 含：五入口中的 A（有数据）、B（有目标）、C（有代码）；G1–G5 生成契约；重生成出 diff 不覆盖。
- 不含：入口 D（对比，在 07 评测）与入口 E（教师，在 08 蒸馏）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| CLI | `ftflow new` / `plan` / `import` / `verify --standalone` |
| 契约 | G1 不 import ftflow｜G2 README 三条命令｜G3 路径相对｜G4 版本钉死｜G5 移走可跑 |
| 产物 | `projects/<name>/` 目录树（§6.7） |

## 验收

| 判据 | 证据 |
| --- | --- |
| M1 | 导出工程在干净 venv 跑通（§13） |
| G5 | 移走平台目录后 `verify --standalone` 退出码 0 |
| 手改 | 重生成时给出 diff，不静默覆盖 |

## 用户故事（原文）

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

#### US-IMPORT-001 接管已有脚本（P1）

**作为** 平台工程师，**我想** 把现有 `train.sh` 接进来，**以便** 统一记录与对比，不改原脚本。

- Given 一个 `train.sh`（含 torchrun 或 llamafactory-cli 调用），When `ftflow import my-proj --from ./train.sh`，Then 生成包装工程：`train/train.py` 调用原脚本，解析出数据路径、模型、超参写入 `project.yaml`。
- Given 原脚本需要环境变量，When import，Then 生成 `.env.example` 并在 README 写明，不把真实值写进仓库。
- Given 导入后运行，When `ftflow run my-proj`，Then 产出统一 `experiments/exp-NNN/`，原脚本文件哈希不变。

## 风险

- 模板膨胀成第二套实现 → 模板只放骨架与调用，业务在 runtime。
