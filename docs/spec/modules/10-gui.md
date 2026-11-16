# 10 本地界面

| 项 | 取值 |
| --- | --- |
| 模块 | 10-gui |
| 故事 | US-UI-001、US-UI-002、US-UI-003、US-UI-004、US-UI-005、US-UI-006（6 个） |
| 里程碑 | M7（2 周） |
| 代码 | `web/` |
| 上游依赖 | 全部后端模块 |
| 被谁依赖 | — |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

v0.1 主路径全在页面上点通：工程、数据、蒸馏、训练、远程与交付，并且每个按钮给等价 CLI 预览。

## 范围

- 含：`ftflow web` 启动与访问、五类工作台、命令预览与高级参数。
- 不含：前端业务规则（判定在 core/api）；公开发布（默认只绑 127.0.0.1）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| 入口 | `ftflow web` ~~（默认 127.0.0.1 + 一次性 token）~~ → （默认 `--host 127.0.0.1`；非本机监听须 `--host 0.0.0.0` 且必须带 `--token`，token 由调用方给定、平台不自动生成一次性 token）（2026-11-15，原因：按 ftflow --help 订正不可执行参数） |
| 契约 | 前端只渲染 API；写操作带 Idempotency-Key |
| 一致性 | 同一操作 GUI 与 CLI 结果一致（e2e 断言） |

## 验收

| 判据 | 证据 | 状态 |
| --- | --- | --- |
| M7 | 主路径全部在页面上点通，e2e 通过（§13） | **未达成**：第一段（只读）+ 第二段（写操作）已落地——工程列表（摘要 + cursor 分页）、Spec 详情、任务表、一键启动、停止、SSE 实时日志、命令预览；**训练台折线已落地**：任务表多出步数/loss/显存/ETA 列，任务详情给 loss 与显存序列并画成折线（自绘 SVG，不引图表库），序列取自引擎日志的指标行与显存采样文件，列表接口不带序列（详情接口才带）；**蒸馏台已落地**：进度（样本/完成/失败/缓存/截断/花费）、成本预估按钮（`POST …/distill/plan`，不发教师请求）、开始合成按钮（`POST …/distill/run`，Idempotency-Key）、trace 表按 raw/summary/none 过滤；**远程页已落地**：目标登记（别名/主机/用户/端口）、一键测试（首次连接要求人工确认 SSH 指纹，确认后重试）、安装/升级 agent（后台串行、幂等）、状态查询、删除；e2e 与浏览器端视觉回归未做 |
| 安全 | 默认不暴露公网；非本机监听必须带 token（CLI 层强制） | 已达成：`ftflow web --host 0.0.0.0` 无 token 直接拒（退出码 2）；带 token 时 `/openapi.json` `/docs` `/redoc` 关闭 |
| 预览 | 每个写操作显示等价 CLI | 已达成：详情接口给 `actions[{id, cli}]`，写操作响应带 `cli`；前端只渲染后端给的命令串 |

**分阶段交付**：M7 第一段（只读）已落地并有 API 测试。第二段（写操作）已落地：`POST /api/projects/{name}/runs`（必须带 `Idempotency-Key`，同键回放同一任务，换动作不共用作用域）、`POST /api/projects/{name}/jobs/{job_id}/stop`（SIGTERM→宽限→SIGKILL）、`GET /api/projects/{name}/jobs/{job_id}/logs`（SSE 增量日志，先补历史尾巴，任务终态后收流）。训练台折线已落地：`GET /api/projects/{name}/jobs/{job_id}` 多给一段 `series`（loss 按步号、显存按秒），前端 `web/src/lib/chart.ts` 算坐标、`web/src/components/MetricChart.tsx` 画线，几何自检跑 `node web/scripts/check_chart.mjs`（pytest 里也过一遍）。e2e、浏览器端视觉回归、蒸馏台与远程页属后续段。接口现状见 `src/ftflow/api/app.py`。

新增接口：`GET …/distill`（进度）、`POST …/distill/plan`（预估）、`POST …/distill/run`（起跑，返回 job）、`GET …/distill/traces?source=&limit=`（trace 表）。后台跑批走 job kind `distill.run`（`python -m ftflow.runtime.distill_cli`），日志与状态和其它任务同一条链路。

远程页接口：`GET /api/targets`（列表）、`POST /api/targets`（登记，201）、`DELETE /api/targets/{alias}`、`POST /api/targets/{alias}/test`（`accept_new_host_key` 默认 false，指纹未确认时回 502 并给出 SHA256）、`GET /api/targets/{alias}/status`、`POST /api/targets/{alias}/deploy`（202，同别名串行）。

## 用户故事（原文）

#### US-UI-001 启动与访问（P0）

- Given `ftflow web --port 8787`，When 启动，Then 打印 URL；默认只绑 127.0.0.1，~~`--allow-remote` 才绑 0.0.0.0 并要求 token~~ → 非本机监听用 `--host 0.0.0.0 --token <token>`（2026-11-15，原因：按 ftflow --help 订正不可执行参数：web 只有 `--host` / `--port` / `--token` / `--static`，无 `--allow-remote`，也不自动生成一次性 token）。
- Given 打开首页，Then 首屏 2 秒内出现工程列表；未带 token 的请求返回 401。

#### US-UI-002 工程与数据（P0）

- Given 工程列表，When 点进工程，Then 看到阶段、Spec 摘要、数据版本、最近 run 与 git 状态。
- Given Data 页，When 点「画像」，Then 显示字段、长度与 token 分布、前 50 行预览；When 点「构建」，Then 生成新版本并刷新。
- Given 危险操作（覆盖版本、删除产物），Then 二次确认并显示影响范围。

#### US-UI-003 蒸馏台（P0）

- Given 教师配置表单，When 填完，Then 先跑 plan 显示预估成本，不调教师 API。
- Given 点「开始合成」，Then 进度按 done / failed / cached 更新，可暂停；trace 表按 raw / summary / none 过滤。
- Given 通过率低于阈值，Then 顶部告警并给拒绝原因分布。

#### US-UI-004 训练台（P0）

- Given 工程页，When 点「一键启动」，Then 等价于 `ftflow run --detach`，2 秒内出现 run 卡片。
- Given 运行中，Then 日志经 SSE 实时追加、loss 与显存折线每 5 秒刷新；重启记录与 `diagnosis.md` 可展开。
- Given 点「停止」，Then 二次确认后发 SIGTERM，状态变 cancelled。

#### US-UI-005 远程与交付（P0）

- Given Targets 页，When 点「添加目标」，Then 填 SSH 信息后可「测试连接」「安装 agent」，状态列显示 ready / degraded / unreachable。
- Given 工程页「导出」，Then 跑 `verify --standalone` 并逐条显示检查结果；「起服务」显示健康探活结果。

#### US-UI-006 命令预览与高级参数（P0）

- Given 任意操作按钮，When 展开「命令预览」，Then 显示等价 CLI 命令，可复制。
- Given 高级参数，Then 用 YAML 编辑器改，保存前做 schema 校验并显示 diff；前端不写业务规则，全部经 API。

## 风险

- 前端复制业务规则 → 只渲染，不判定。
