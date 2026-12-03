# 模块化 PRD 索引

把 57 个用户故事拆成 11 个可独立开发、可独立验收的模块。每个模块一份文件，故事原文照搬，不重复改写。

| 模块 | 名称 | 故事数 | 里程碑 | 代码（实际路径） | 上游依赖 |
| --- | --- | --- | --- | --- | --- |
| [00](00-platform.md) | 平台基础与 Spec | 3 | M0/M12 | `src/ftflow/cli/` `src/ftflow/core/` `src/ftflow/core/{errors,doctor}.py`（ADR-0021/0023） | — |
| [01](01-generate.md) | 工程生成与导入 | 5 | M1 | `src/ftflow/core/generator.py` `src/ftflow/core/export.py` `src/ftflow/core/importer.py` `templates/` | 00 平台 |
| [02](02-data.md) | 数据管线 | 6 | M1 | `templates/project/build_data.py.tpl` `src/ftflow/core/importer.py` | 00 平台 |
| [03](03-agent.md) | 数据 Agent | 4 | M1–M2 | `src/ftflow/agent/proposals.py` `src/ftflow/agent/apply.py` `src/ftflow/core/profile.py` | 02 数据、00 平台 |
| [04](04-runtime.md) | 执行与观测 | 4 | M2 | `src/ftflow/core/runner.py` `src/ftflow/core/jobs.py` `src/ftflow/core/locks.py` `src/ftflow/supervisor/` | 00 平台、05 后端 |
| [05](05-backends.md) | 配方与训练后端 | 4 | M2 | `src/ftflow/adapters/` `templates/project/train/` | 00 平台 |
| [06](06-manage.md) | 后台托管与工程管理 | 6 | M2 | `src/ftflow/supervisor/` `src/ftflow/api/` `src/ftflow/core/vcs.py` | 04 执行 |
| [07](07-eval.md) | 评测、对比、服务与导出 | 6 | M3/M12 | `src/ftflow/core/{audit,report,sweep,export,model_export}.py` `templates/project/{eval.py.tpl,serve/app.py.tpl}`（ADR-0023） | 04 执行、05 后端 |
| [08](08-distill.md) | 蒸馏 | 7 | M6 | `src/ftflow/runtime/distill.py` `templates/project/distill/` | 02 数据、00 平台 |
| [09](09-remote.md) | 远程部署 | 6 | M5 | `src/ftflow/deploy/remote.py` | 04 执行、06 后台 |
| [10](10-gui.md) | 本地界面 | 6 | M7/M12 | `web/` `src/ftflow/api/{app,common,routes_projects,routes_data,routes_playground}.py`（ADR-0021/0022） | 全部后端模块 |
| [11](11-chat.md) | 对话式训练工作流 | — | M1(11e)+后续 | `src/ftflow/core/chat.py` `src/ftflow/agent/planner.py` `src/ftflow/agent/tools.py` `web/src/components/ChatView.tsx` | 全部既有模块（复用执行/生成/部署） |

```mermaid
graph LR
  00[00 平台基础] --> 01[01 生成与导入]
  00 --> 02[02 数据管线]
  02 --> 03[03 数据 Agent]
  00 --> 05[05 配方与后端]
  05 --> 04[04 执行与观测]
  04 --> 06[06 后台托管]
  04 --> 07[07 评测/对比/服务]
  02 --> 08[08 蒸馏]
  04 --> 09[09 远程部署]
  06 --> 09
  01 --> 10[10 本地界面]
  06 --> 10
  07 --> 10
  08 --> 10
  09 --> 10
  01 --> 11-chat[11 对话工作流]
  04 --> 11-chat
  05 --> 11-chat
  06 --> 11-chat
  07 --> 11-chat
  08 --> 11-chat
  09 --> 11-chat
  10 --> 11-chat
```

## 怎么用

- 开发一个模块：只读自己那份 + 上游那份，改需求先改模块文件。
- 跨模块变更：先改 `prd-v0.2.md` 的 §13 里程碑与 §10 契约，再改受影响模块，同一提交。
- 模块文件与 `prd-v0.2.md` 冲突时，以模块文件为准，并回写基线。
- 故事 ID 与退出码沿用 `prd-v0.2.md` §10.4，不另起一套。

## 与基线的关系

`docs/spec/prd-v0.2.md` 是 v0.2.3 全量基线，保留用于对照与归档。本目录自 2026-11-03 起是开发工作单元。
