REQ: REQ-OPS-001

# ADR-0019 监控事件流 `state/signals/` 与远端指标采集（agent 惰性采样）

- 状态：已接受（2026-11-14）；设计先行 — `monitor.py` / `monitor/rules.py` 尚未创建，11d 落地（2026-11-15）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/supervisor/monitor.py`（周期评估器）、`src/ftflow/supervisor/monitor/rules.py`（规则表）、`src/ftflow/supervisor/daemon.py`（主循环挂载点）、`src/ftflow/adapters/llamafactory.py`（METRIC_KEYS 扩展）、后续 API 的 events SSE 路由（接线批）
- 相关：05-ops §3（监控设计）、00-overview §4.4（执行域九事件名）、§6.7 #6（证据目录只增不删）、§3.5 #5（诊断结论必须引用证据）、REQ-OPS-001/005；开放问题 #17/#18

## 背景

05-ops §1.2 盘点出四个感知层缺口：训练中无人看指标（现有诊断只在进程失败后触发）、无结构化事件流（状态迁移/告警/自愈埋在 `job_events` 与日志文本里，GUI 与对话无法订阅）、资源采集只有本地整卡显存、步速（tokens_per_s）与 eval_loss 不采集。监控需要一个「先落盘、再订阅」的事件出口，远端任务需要一条不加长驻线程的指标回传路径。

## 决策

- **事件日志文件即事实源**：monitor 把里程碑、告警、自愈动作追加为 `state/signals/{job_id}.jsonl` 的一行，格式 `{"seq": <int>, "event": "<名>", "at": "<ISO8601>", "data": {...}}`；只增不删（AGENTS §6.7 #6）。载荷只放值类型与 ID（AGENTS §3.4 #3）。
- **SSE 只是文件的投影**：后续 `GET /api/projects/{name}/jobs/{job_id}/events` 用 `core/logs.py` 的字节游标增量读该文件，终态收流。monitor 保证**先落盘后推流**——文件没写进去的事件不存在。
- **事件名固定九个**（00-overview §4.4 执行域）：`train.milestone.epoch_done`、`train.milestone.progress`（只在 25/50/75% 各发一次）、`train.alert.metric`、`train.heal.applied`、`train.heal.approval_required`、`train.retry.scheduled`、`job.finished`、`job.failed`、`job.lost`。seq 在文件内单调自增，从既有行数续起，daemon 重启不断号。
- **节流三档**：细粒度指标（loss 曲线、显存折线）不进事件流，只进 GUI（`runner.job_series` + 既有日志 SSE）；里程碑与异常进事件流；**对话内**只消费 `milestone`/`alert`/`heal`/终态四类，且 monitor 按 dedup_key 做 **10 分钟抑制窗口**（同类告警窗口内只落一行），一条训练全程对话消息不超过约 8 条。
- **远端指标走「agent 被拉取」（开放问题 #17 裁决）**：远端不加长驻采样线程、agent 不持有连接；控制面沿用 `job_status`/`job_log` 每 5s 轮询，随状态请求**顺带**拉一次远端资源指标（P2 的 agent 端点 `GET /jobs/{id}/metrics`，agent 端每 30s 落一行），失联 60s 标 lost 的既有口径不变。P1 远端只有训练侧指标（日志已被 dispatch 拉回本地同一位置，monitor 只在本地读文件，不区分任务在哪台机跑）。
- **本地资源采样**：monitor 循环内新增 run 目录 `host_samples.jsonl`，30s 一行 `{gpu_util_pct, gpu_temp_c, disk_free_kb}`；`nvidia-smi` 查询照 `core/vram.py` 模式。MPS/无卡机器**不产该文件**（查不到就标缺，不让「查不到」看起来像「0 利用率」）。
- **tokens_per_s（开放问题 #18 裁决）**：字段进 `METRIC_KEYS`（`eval_loss` 一并加入），但 LF 0.9.5 日志里是否真有该字段未实测——规则表 tokens_per_s 行**降级为「缺」**：日志里解析不到就跳过该规则、availability 标「缺」，绝不用猜测值触发告警。
- **规则只产告警（REQ-OPS-001）**：`rules.evaluate` 是纯函数，输出 finding（id/signal/severity/evidence[日志行号]/suggestion/dedup_key）与 availability；monitor 只把 finding 写进 `train.alert.metric` 行。monitor 全路径不发信号、不改 pid 文件、不杀进程；杀进程唯一出口是人工 `ftflow stop`（R1）。

### 被否方案

- **推送式远端上报**（agent 主动连控制面）：agent 无状态、只绑 127.0.0.1 经 ssh 调用是既有安全边界，推送要开入站通道或长连接，破坏「平台不持有远端进程」的模型；轮询已验通（gpu198 全链路）。
- **WebSocket 事件总线**：为九类低频事件引入常驻连接与心跳管理，超出当前需求；文件投影 + 既有 SSE 模式（`_stream_log`）够用，且断线补发靠文件天然成立。
- **全量指标进事件流/对话**：loss 曲线每 5s 一点会把对话冲爆，违反节流三档；GUI 折线已有 `job_series` 通道。

## 后果

- `state/signals/` 成为对话与 GUI 的事件事实源：接线批只加一条 SSE 路由读文件，不再碰 monitor；事件与 `job_events`（状态机审计）双轨并存，互不替代。
- monitor 每轮读日志增量与全量指标序列（与 `runner.job_metrics` 同量级开销），历史遗留大日志靠 `logs.tail_start` 的 64KB 尾窗限幅；规则全量重算靠 dedup_key 抑制重复告警。
- daemon 重启后同一条告警可能再发一次（抑制窗口在内存里）：可接受，窗口内重复条数有限。
- tokens_per_s 相关结论在首次真实冒烟（#18）前一律「缺」，不构成误报；实测确认字段后把该行从降级清单移除即可，规则代码不用改。
