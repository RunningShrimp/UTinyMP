# 阶段 5 · 部署、监控与修复训练任务（~~设计稿 · 待评审~~ → 已评审收口（2026-11-13）；11d 已实现（2026-11-16：orchestrate/monitor/rules/事件 SSE/heal·decision/deploy 路由））

> 日期 2026-11-12｜上游：[00-overview.md](00-overview.md)｜验收编号：REQ-OPS-001~006（按本文 §7 GWT 顺序，总览已登记）
> 依据：§3.4 Job 状态机、§3.5.5 诊断规则（重试 ≤2 次、自愈白名单、结论必须带证据）、R1/R6/R7/R11 红线；诊断判读表迁移自 `docs/guide/efficient-training-research.md` §5.4 与 §7.6。
> 说明：本稿原「Step 5」，验收编号 REQ-OPS 由总览统一指定。

## 1. 现状探查：已有能力与缺口

### 1.1 已有能力（本设计全部复用，不重造）

| 能力 | 位置 | 与本阶段的关系 |
| --- | --- | --- |
| Job 状态机 + 审计 + 幂等表 | `src/ftflow/core/jobs.py`（条件 UPDATE 守卫、`job_events`、`idempotency` 表、`running_job` 把 lost 算在跑） | 部署编排与修复动作的唯一状态入口 |
| 本地托管与收尸 | `supervisor/daemon.py`（5s 轮询）、`supervisor/service.py`（`start_detached`、`stop_job` 人工显式停、`reap` 孤儿只记事件不杀） | 监控循环挂进 daemon 主循环 |
| 白名单自愈（已存在） | `supervisor/worker.py` `_run_with_restart` → `supervisor/recovery.py`（OOM 模式 `detect_oom`、`plan_fix`：batch_size 减半 / grad_accum 翻倍 / cutoff_len 降上限，边界 1/1024/4096；`apply_plan` 改 Spec+配方并回读校验、失败整体回滚；`recovery.json` 只增不删；越界退出码 6 等审批） | L1/L3 的执行体已落地，监控层只补「周期性评估」与「远端路径」 |
| 瞬时失败重启 | `worker.py` `RETRYABLE_EXITS={9,125}`、信号死亡重试、退避 `runtime.backoff_at`（10/30/60s）、SIGINT/SIGTERM 不复活 | L2 的执行体已落地 |
| 远端派发与补收 | `deploy/dispatch.py`（同步→派发→5s 轮询→60s 失联标 lost→`collect` 重连补收，manifest+sha256 校验）、`deploy/remote.py`（`ensure_remote_image` digest 校验退 18、`gpu_plan` CDI→显式绑定退 10、`sync_project`、agent 只绑 127.0.0.1 经 ssh urllib 调用） | 部署编排直接调用，只加聚合层 |
| 指标解析 | `core/runner.py` `job_metrics`/`job_series` + `adapters/llamafactory.py` `parse_metrics`（loss/learning_rate/epoch/grad_norm、error 行、epoch_index、ETA）、`core/vram.py` sampler（1s 整卡显存，`vram.json` + `vram_samples.jsonl`） | 监控信号源 |
| 日志增量 | `core/logs.py`（字节位置 `tail_start`/`read_new`，SSE 与 CLI 共用） | 监控评估器与事件流 SSE 的读法 |
| API | `api/app.py`：jobs 查询含 metrics+series、日志 SSE（0.5s 轮询）、`POST /runs` 与 `/stop` 带 Idempotency-Key、targets CRUD/test/status/deploy、Problem Details | 新路由按同契约加 |

### 1.2 缺口（本设计新增）

1. **周期性监控评估器不存在**：现有诊断只在「进程失败后」触发（worker 重启路径），训练中 loss 震荡、过拟合、NaN 无人在看。
2. **无结构化事件流**：只有日志 SSE；状态迁移/告警/自愈动作埋在 `job_events` 与日志文本里，GUI 与对话无法订阅。
3. **资源侧采集窄**：只有本地整卡显存；无 GPU 利用率/温度/磁盘；远端任务完全没有采样路径（vram sampler 不在远端运行）。
4. **步速缺失**：`METRIC_KEYS` 只有 4 项，无 tokens-per-s，ETA 只按 epoch 外推。
5. **eval loss 不采集**：过拟合判定无从落地。
6. **远端任务无自愈**：`dispatch_train` 失败只标 failed，白名单自愈只覆盖本地 worker 路径。
7. **无告警与对话回填格式**、**无部署预检聚合与幂等**（各项预检分散在 `_require_ready`/`ensure_remote_image`/`gpu_plan`/`ensure_remote_cache`）。

## 2. 部署编排

**步骤序列**（新增 `src/ftflow/deploy/orchestrate.py`，全部调用既有函数）：

1. `preflight_deploy(root, name, alias|local)`：聚合六项——① Spec 校验（`spec.load_project`，复用）；② 数据版本就绪（`datasets/validated` 存在且 dataset.yaml 带指纹）；③ 引擎版本（`runner.preflight` 的 METHOD/ENGINE 两项）；④ 硬件（远端：`remote.probe` + `gpu_plan` 探测；本机：GPU 检查）；⑤ 镜像 digest（`ensure_remote_image`，不符退 18）；⑥ 模型可达性（远端缓存目录 + ModelScope 探测，扩展项，失败退 10）。任一不过返回字段级 Check 列表，错误码沿用 `PREFLIGHT_EXIT=10`。
2. **目标机确认（对话内）**：平台列出候选（local / 已登记 remote），带预检结论；用户点头后进入派发。首次连接按既有流程走指纹确认（`ensure_host_key`，`--accept-new-host-key` 人工核对）。
3. 派发：本机走 `service.start_detached`，远端走 `dispatch.dispatch_train(detach=True)`；写命令凭证（`write_credentials`，五件套 cmd.json 已有）。
4. **幂等**：API 新增 `POST /api/projects/{name}/deploy`，`Idempotency-Key` 必填，scope=`deploy:{name}:{target}`，走 `jobs.idempotency_claim/bind/lookup` 现有表——重复点击回放同一 job，不起第二个训练（§3.4.4）。同工程并发仍由 `reject_concurrent`（退 17）兜底。

## 3. 监控设计

### 3.1 指标采集

- **训练侧**：统一「日志即指标源」。本地任务的日志由 worker 落 `state/logs/{job_id}.log`；远端任务的日志已被 `dispatch._wait_and_collect` 每 5s `job_log` 拉回同一位置（`_write_log`）。因此监控评估器（新增 `src/ftflow/supervisor/monitor.py`）只在**本地**读文件，不区分任务在哪台机跑。扩展 `METRIC_KEYS` 增加 `eval_loss` 与 `tokens_per_s`（LLaMA-Factory 日志的 logging step 行已含 `{...}` 字典，解析器不用换格式）。快照频率 = 轮询频率 5s；落盘不新增文件——序列由 `job_series` 现算，`status.json`/`vram.json` 五件套口径不变。
- **资源侧**：本地复用 `vram.sampler`（1s 显存）；新增 `host_samples.jsonl`（run 目录内，30s 一行：gpu_util_pct / gpu_temp_c / disk_free_kb），由 monitor 循环采样。远端侧新增 agent 端点 `GET /jobs/{id}/metrics`（agent 内每 30s 采一次 `nvidia-smi` 落远端 `state/jobs/<id>.metrics.jsonl`，控制面随状态轮询拉回）——**新增**，P2 交付；P1 远端先只有训练侧指标。
- **方向定为「远端 agent 被拉取」而非推送**：与现有 `job_status`/`job_log` 同模式，agent 不持有连接，控制面失联 60s 标 lost 的既有逻辑不变。

### 3.2 推送与节流

- **事件流**（新增）：monitor 把里程碑/告警/自愈动作追加到 `state/signals/{job_id}.jsonl`（只增不删，§6.7 #6），事件名按 §3.4.1 命名：`train.milestone.epoch_done`、`train.milestone.progress`（仅 25/50/75%）、`train.alert.metric`、`train.heal.applied`、`train.heal.approval_required`、`train.retry.scheduled`、`job.finished`、`job.failed`、`job.lost`。API 新增 `GET /api/projects/{name}/jobs/{job_id}/events`（SSE），复用 `core/logs.py` 的字节位置增量读法与终态收流逻辑。
- **节流三档**：细粒度指标（loss 曲线、显存折线）只进 GUI（现有 `job_series` + 日志 SSE）；里程碑与异常进事件流；**对话内**只消费事件流中 `milestone`/`alert`/`heal`/终态四类，且同类告警 10 分钟抑制窗口（monitor 内去重），一条训练全程对话消息不超过约 8 条。

### 3.3 诊断信号规则表（固化进 `monitor/rules.py`）

判读依据迁移 `docs/guide/efficient-training-research.md` 的 loss 诊断与失败模式结论（§5.4、§2.2 显存瓶颈、§7.6 社区失败模式）：

| 信号（来自日志序列） | 判断 | 建议动作 |
| --- | --- | --- |
| loss 逐点方差骤增、持续震荡 | 学习率过大 | 提示下调 lr（白名单外→仅提示+findings，人工改 Spec） |
| train loss 降、eval loss 连续 2 个 eval 点回升 | 过拟合 | 提示减 epoch / 加正则；不自动改 |
| loss=NaN 或负无穷 | fp16 溢出或 lr 过大 | 告警；建议改 bf16（白名单外，人工） |
| grad_norm > 均值×10 持续 3 个 logging step | 梯度爆炸 | 告警+提示 grad clip |
| eval_loss 长期不动 | 数据量不足或任务过易 | 建议回第 2 步补数据 |
| 显存峰值 > 总量 90% | OOM 前兆 | 预警（不等真 OOM） |
| tokens_per_s 较基线跌 >50% | 环境降速（共享卡/磁盘满） | 提示检查，无自动动作 |

规则只**产出 findings 与告警**，不直接改参数——改参数仅限第 4 节白名单路径。

## 4. 自动修复设计（严格遵守 §3.5.5）

| 级别 | 检测信号 | 修复动作 | 审批档位 | 执行体 |
| --- | --- | --- | --- | --- |
| L1 可自愈 | 日志命中 `recovery.OOM_PATTERNS`（或显存预警 + 实际 OOM） | `recovery.plan_fix`：batch_size 减半、grad_accum 翻倍（等效 batch 不变）、cutoff_len 降上限；`apply_plan` 改 Spec+配方 | 可逆写：**自动 + 审计**（recovery.json + job_events + `[heal]` 日志行，已有） | `worker._recover`（复用，零改动） |
| L2 可自动重试 | 退出码 ∈ {9,125} 或信号死亡（非 SIGINT/SIGTERM）；dispatch 网络抖动 | 进程级：按 `runtime.restart` 上限退避 10/30/60s 重启；会话级：§3.5.5 诊断重试 ≤2 次（30s/120s）仅用于告警类软故障；远端断线走 `collect` 补收不重启 | 自动 | `worker._run_with_restart`、`dispatch.collect`（复用） |
| L3 需人工 | 白名单用尽（batch=1/accum=1024/cutoff 达标仍 OOM）；连续失败 ≥3；NaN/过拟合等白名单外建议；R1 场景 | 停下等审批（退出码 6，`_note_approval` 已有）；**绝不杀在跑进程**——`ftflow stop` 是唯一杀进程出口，且本身是人工显式命令；换目标机重派 = R4 审批 | **人工审批**（R4） | 新增 `POST /api/projects/{name}/jobs/{job_id}/heal/decision`（Idempotency-Key，审计入 job_events） |

**落点（R7）**：一切修复只改 Spec 与配方的**下一轮**渲染物（重启即新进程读新配方），在跑进程零触碰；审批通过的新动作同样只产生「重派/重试」，不产生信号。

**findings 格式**（新增，落 `experiments/exp-NNN/findings.json`，与既有人读的 `diagnosis.md` 并存）：

```json
{"id":"F-001","signal":"oom","severity":"error",
 "evidence":[{"path":"state/logs/job-xxx.log","line":1204,"text":"CUDA out of memory..."}],
 "conclusion":"batch_size=8 超出显存","action_taken":[{"field":"batch_size","before":8,"after":4}],
 "suggestion":"若再次 OOM 需人工评估 seq 并行","at":"2026-11-12T10:00:00+08:00"}
```

结论必须引用 `status.json`/`error.json`/日志行号，无证据不出 finding（§3.5.5）。

## 5. 对话回填

新增消息类型 `train_report`（`core/report.py` 扩展，P1 只做 CLI/对话层渲染）：

- **成功**：摘要一句 + 关键数字（耗时、epoch 数、final/eval loss、显存峰值 MiB、平均 tokens/s）+ 证据路径（summary.json / findings.json）+ 建议按钮：`查看评测报告` / `直接导出` / `对比基座`。
- **失败**：findings 逐条（信号+证据路径）+ 建议。**闭环引导**：finding 指向超参 → 按钮回到第 3 步（对话内改 Spec 再跑，走阶段 4 的 `spec_field` 路由）；指向数据（eval_loss 平坦、数据量不足）→ 回到第 2 步（补数据提案，走数据 Agent）。
- **告警**：单条、带抑制去重；`approval_required` 类在对话内渲染为审批卡片（批准/驳回，批准即调 heal/decision）。

## 6. 时序图

```mermaid
sequenceDiagram
    participant U as 用户(对话)
    participant O as orchestrate
    participant D as deploy/dispatch
    participant A as 远端agent
    participant M as supervisor/monitor
    participant W as worker(重启后新进程)
    participant J as JobStore

    U->>O: 确认目标机(对话)
    O->>O: preflight_deploy 六项预检
    O->>D: dispatch_train(detach)
    D->>A: sync_project + POST /jobs
    loop 每5s
        D->>A: job_status + job_log(拉回本地日志)
        M->>M: 读日志/资源采样→规则表评估
        M-->>U: 事件流: milestone(节流)
    end
    Note over A: 训练进程 OOM 崩溃
    D->>J: 轮询发现远端失败→落日志
    M->>M: detect_oom 命中→plan_fix(白名单内)
    M->>J: 事件 train.heal.applied + recovery.json
    M->>D: 白名单修复已落 Spec, 重新派发(L1自动)
    D->>A: 新 argv(新配方)再派发
    W->>W: 按 batch减半/accum翻倍 跑完
    D->>A: manifest+sha256 拉回产物
    D->>J: mark_finished(succeeded)
    M-->>U: train_report(成功, 关键数字+证据路径+按钮)
```

## 7. 验收判据（GWT）

1. **REQ-OPS-001（R1 被遵守）**：Given 训练 running 且 monitor 检出 loss 震荡，When 规则表评估完成，Then 只新增 `train.alert.metric` 事件与 finding，`job_events` 无任何杀进程记录、pid 文件不变、进程组仍存活。
2. **REQ-OPS-002（白名单外必审批）**：Given OOM 且 batch_size=1、grad_accum=1024、cutoff_len≤4096，When worker 走 `_heal_plan`，Then `plan.requires_approval=true`、退出码 6、job_events 记「自愈停下等审批」、无自动重跑；批准前再 OOM 不会改任何文件。
3. **REQ-OPS-003（lost 不重复启动）**：Given 远端失联超 60s 已 mark_lost，When 同工程再次发起训练，Then `reject_concurrent` 退 17；`collect` 重连后落真实终态，job_events 补记断线区间。
4. **REQ-OPS-004（断线重连补收）**：Given lost 任务重连成功，When `ftflow target collect` 执行，Then 日志与产物按 manifest sha256 校验回本地，summary/error 落五件套，终态由真实退出码决定。
5. **REQ-OPS-005（部署幂等）**：Given 同一 Idempotency-Key 重复 `POST /deploy`，When 第二次到达，Then 返回 `replayed=true` 与同一 job_id，远端只有一个训练进程。
6. **REQ-OPS-006（自愈只影响下次启动）**：Given OOM 自愈成功，When 对比前后 cmd.json 与 recovery.json，Then 在跑（崩溃前）进程的命令凭证不变，新进程按 before/after 新值起跑，旧进程无任何信号送达。

## 8. 开放问题（并入总览 §8）

总览 #17（远端 agent 指标惰性采样 vs 长驻线程）、#18（tokens_per_s 字段实测）、#19（两套退避边界写进 gates.md）、#20（审批独立 approvals 表）；远端自愈配方漂移口径（升格 ADR-0020）。
