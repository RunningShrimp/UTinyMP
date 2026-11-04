REQ: US-AGENT-001、US-AGENT-002、US-AGENT-004

# ADR-0004 Agent 在平台侧，生成工程只运行与训练

- 状态：已接受（2026-11-04）
- 决策者：rs + AI 评审
- 影响范围：`core/spec.py`、`templates/project/project.yaml`、`core/verify.py`（G6）、`agent/*` 产物路径、PRD §7/§8.5、AGENTS §6.7

## 背景

平台的定位是 Agent-native 的生成与执行平台：Agent 和用户交流需求、生成工程代码、收集与分析数据、诊断部署异常；生成工程只负责运行和训练模型。此前 `project.yaml` 带 `agent:` 段，提案与审计也写在工程目录里，等于把平台概念塞进了生成物，工程脱离平台后语义不完整。

## 决策

- 生成物 Spec 不再有 `agent` 字段；出现即校验失败（Strict 模型 extra=forbid）。
- 平台侧 Agent 的产物写到 workspace：`agent/proposals/<name>/`、`agent/audit/<name>.jsonl`、`agent/snapshots/<name>/`。
- 生成物契约新增 G6：`project.yaml` 不得含 `agent` 段；工程内不得出现 `proposals/` 或 `experiments/agent/`。
- `runtime.agent_fix` 改名 `auto_fix`（确定性重启自愈策略，不是 LLM Agent）；不做向后兼容，旧键直接报字段错误（2026-11-04 用户决定）。

## 后果

- 生成工程可完全脱离平台运行，G1–G6 由 `verify` 拦截。
- 旧工程若带 `agent:` 段会在 `validate`/`verify` 时报错，删掉该段即可。
- Agent 改动仍出 diff（提案 YAML 与管线 diff），审批与审计链路不变。
