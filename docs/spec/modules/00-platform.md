# 00 平台基础与 Spec

| 项 | 取值 |
| --- | --- |
| 模块 | 00-platform |
| 故事 | US-WS-001、US-SPEC-001、US-SPEC-002（3 个） |
| 里程碑 | M0（3 天） |
| 代码 | `cli/` `core/` |
| 上游依赖 | — |
| 被谁依赖 | 全部模块 |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

把「一个平台 + 多个工程」的边界立起来：workspace 初始化、Canonical Spec 校验、Python SDK。后续模块都依赖这里的 Spec 与 CLI 骨架。

## 范围

- 含：workspace 与工程目录创建、`project.yaml` 校验、字段级报错、SDK 与 YAML 同源。
- 不含：各业务字段的实现语义（在 02 数据、05 后端、08 蒸馏模块里）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| CLI | `ftflow init` / `new` / `validate` / `--help` |
| Spec | Pydantic Canonical Spec + 生成 JSON Schema |
| 退出码 | 0 成功；2 配置/校验错误；字段错误带 JSON Pointer |

## 验收

| 判据 | 证据 |
| --- | --- |
| M0 | `new` 出目录，`validate` 全绿（§13） |
| Spec | 坏字段返回字段级错误，退出码 2 |
| SDK | 同一字段 YAML 与 SDK 生成同一 Spec |

## 用户故事（原文）

#### US-WS-001 初始化 workspace（P0）

**作为** 工程师，**我想** 一条命令建好平台目录并看到有哪些工程，**以便** 不用记路径。

- Given 空目录，When `ftflow init`，Then 生成 `ftflow.yaml` 与 `projects/ cache/ registry/`，`ftflow list` 输出表头、退出码 0。
- Given 已有 workspace，When 再次 init，Then 拒绝，退出码 2，提示 `--force`。

#### US-SPEC-001 Spec 与校验（P0）

**作为** 工程师，**我想** 用一份 YAML 描述工程，**以便** 进 git、可 review、可迁移。

- Given `project.yaml` 五段齐全，When `ftflow validate cs-bot`，Then 0 error；缺必填字段时报路径与示例。
- Given 只改 `training.backend`，When validate，Then 只报该后端不支持的能力项。

#### US-SPEC-002 Python SDK（P1）

**作为** 平台工程师，**我想** 在脚本里管理工程与运行，**以便** 接 CI。

- Given `from ftflow import Workspace; ws = Workspace.open(".")`，When `ws.project("cs-bot").run(smoke=True)`，Then 与 CLI 产出同一个 run 目录结构。
- 约束：SDK 只用于平台侧；生成物不依赖它。

## 风险

- Spec 过早定死引擎参数 → 统一字段只留语义，引擎私有参数进 `backend_options`。
