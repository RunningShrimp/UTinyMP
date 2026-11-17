# 页面设计覆盖：任务中心（jobs）

> 本文件覆盖 `docs/design-system/ftflow-console/MASTER.md` 的页面级规则；
> 未覆盖处一律以 MASTER 为准。数据源：`GET /projects/{name}/jobs?limit=200`
> （行含 metrics）、`POST /jobs/{id}/stop`、`GET /jobs/{id}/logs`、
> `GET /jobs/{id}/events`（SSE）。

## 布局（相对 Master 的偏差）

- 任务区占满工作台卡片宽度，表格 `overflow-x: auto`（ux-guidelines：
  宽表移动端横向滚，不撑破布局）。
- 列序：时间 / 类型 / 状态 / 步数 / loss / 显存 / ETA / 退出码 / 命令 / 操作。
- 状态过滤 chips 置于表头上方：全部 / running / succeeded / failed /
  其它（queued/lost/cancelled 归并）。chip 用 Master 的 `.chip.active` 语义。

## 状态呈现

- 状态一律 pill（色 + 文字双通道，Master 反模式「color only」）。
- 非终态行（queued/running/lost）：命令列命令可截断，操作列出现「停止」。
- 停止是破坏性动作（R1 边界内的人工停止）：按钮 danger 色，点击即发
  （Idempotency-Key 防双击重复信号），无需二次弹窗——任务可重跑，代价低。
- running/queued 行每 5s 自动刷新（有终态行时停表）；刷新不打断用户滚动。

## 操作

- 「日志」「曲线」沿用现有展开面板；每次只展开一行。
- 停止成功后本地立即把该行置为 cancelled 视觉态，等服务端下次刷新校正。

## 禁止

- ❌ 无确认的批量停止
- ❌ 自动刷新导致的布局跳动（行高固定、命令列截断）
- ❌ 表格内嵌套横向滚动条（日志/曲线一律展开到表格外）

## 远端派发（操作区扩展，2026-11-17）

- 目标选择用 chips：本机（默认）+ 已登记 targets；选非本机才出现
  「派发训练」（POST /projects/{name}/deploy，Idempotency-Key 防重）。
- 预检不过（422）不是错误弹窗：checks[] 渲染成清单，`ok:false` 的项
  走 `--bad` tint，`ok:null`（n/a）弱化——字段级可修复清单，逐项处理后
  可重试。
- 派发成功显示 job_id + CLI；`replayed:true` 注明「同键重放」。
- 指纹确认（退 18）走目标面板的既有确认流，派发按钮不重复该交互。
