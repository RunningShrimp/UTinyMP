# 全流程全功能验收矩阵（2026-11-17）

全新工作区 `~/ftflow-fulltest/` 一次连续会话内执行；Qwen2.5-0.5B-Instruct +
alpaca-gpt4-data-zh（ModelScope 真实收集）。执行人：AI（黑盒 GUI 用
web-gui-tester 方法论，CLI/API 直接驱动）。每行证据可在工作区与本文引用的
提交里复现。

## 1 CLI / API 矩阵

| # | 域 | 功能 | 结果 | 证据 |
| --- | --- | --- | --- | --- |
| A1 | 工程 | init | ✅ | 工作区 9 项 |
| A2 | 工程 | new（含 goal） | ✅ | projects/demo |
| A3 | 数据 | data profile（画像） | ✅ | reports/profile.json |
| A4 | 数据 | run（管线 v001：inspect→normalize→dedupe→split） | ✅ | 18/1/1 行 |
| A5 | 工程 | validate | ✅ exit 0 | — |
| A6 | 工程 | show --plan（管线计划与缓存键） | ✅ | — |
| A7 | 工程 | save（工程 git 提交） | ✅（需 name 参数） | projects/demo git log |
| A8 | 工程 | list | ✅ | — |
| A9 | 工程 | project show | ✅ | — |
| A10 | 交付 | verify --standalone（G1-G6） | ✅ exit 0 | — |
| A11 | 工程 | project list | ✅ exit 0 | — |
| B2 | 镜像 | image build（digest 钉入 Spec） | ✅ | sha256:77573ba2… |
| B3 | 训练 | train（本机 MPS，lora 3 步） | ✅ | exit 0 |
| B4 | 评测 | eval（base vs finetuned） | ✅ | evaluation.json |
| B5 | 审计 | audit（R2 重叠检查） | ✅ exit 0 | leakage.json |
| B6 | 报告 | report（一页结论） | ✅ | report.md |
| B7 | 对比 | sweep（模型×配方组合 + report.md） | ✅ | sweeps/64d3c2ea |
| B8-9 | 服务 | serve --detach + /health + chat 补全 | ✅ | 8031 端口实测 |
| B11 | 观测 | logs（任务日志回读） | ✅ | — |
| C1 | 收集 | agent data --collect --approve（ModelScope 31.8MB） | ✅ | sources.lock+sha256 |
| C2-3 | 数据 Agent | 提案 dry-run / cleaning plan | ✅ | agent/proposals/demo/ |
| D1 | 蒸馏 | distill plan（真实单价估算） | ✅ | $0.000679 |
| D2 | 蒸馏 | distill run --fixture（离线回放 2 样本） | ✅ | 通过率 1.0 |
| D3-4 | 蒸馏 | status / report | ✅ | — |
| D5 | 蒸馏 | distill build（打包 v001） | ✅（重名提示正确） | — |
| E1 | 交付 | export --to（可交付目录） | ✅ | /tmp/demo-deliverable |
| E2 | 接管 | import wrapped --from launch.sh | ✅ | projects/wrapped |
| E3-4/E7 | 管理 | project archive / unarchive / restore | ✅（修复后，见 §3） | tag archive/2026-11-17 |
| E5-6 | 守护 | daemon start / status / stop | ✅ | — |
| F2-4 | 远端 | target add / test(accept 指纹) / deploy | ✅ | gpu198 systemd |
| F5 | 远端 | train --target gpu198（GPU 容器镜像） | ✅ | succeeded，VRAM 1779 MiB |
| F6 | 远端 | target collect（24+ 文件补收） | ✅ | sha256 校验通过 |

## 2 GUI E2E 矩阵（web-gui-tester 方法论，8032 端口）

| # | 测试点 | 结果 | 证据 |
| --- | --- | --- | --- |
| G1 | 工作台渲染（选型/漂移/文件树/任务表 全真实数据） | ✅ | 会话截图 |
| G2 | 任务过滤 chips（成功 → 5 行全 succeeded，failed 被滤） | ✅ | 会话截图 |
| G3 | 切换 wrapped 工程（import Spec/手改徽标/空态诚实） | ✅ | 会话截图 |
| G4 | 数据与报告三卡（v001 current/无重叠+缺分片明细/评测对比三行真实数字） | ✅ | 会话截图 |
| G5 | 蒸馏面板（fixture trace 2 条 + 成本 $0.00001386） | ✅ | 会话截图 |
| G6 | 空输入发送 disabled / 历史会话审批卡「已批准」 | ✅ | 快照 |

## 3 实测抓出并当场修复

1. **archive 与 save 口径不一致**（E 段）：save 只提交白名单内文件，
   regenerate 暂存 `*.ftflow-new` 永远 untracked → archive 的 is_clean
   永远拒绝，hint 指的「先 ftflow save」走不通。修：归档口径忽略
   `*.ftflow-new`（`is_clean_for_archive`），project health 的 dirty
   展示不变。
2. **collect 的 exp 编号错位提示**（F 段观察）：collect 输出「skipped
   experiments/exp-005/vram.json」——远端 exp 编号与本地错位时按
   「已有不覆盖」跳过，行为正确但提示语易误解（观察项，未改）。

## 4 边界与环境记录

- 本机 image build 需要先 `podman machine start`（环境状态，非平台 bug）。
- `distill run --fixture` 需要传回放 JSONL 路径（README 未写明参数形态）。
- serve 停止走 pkill 时任务行要等下一次状态读取才落终态（已知观测项）。
- 本轮 GPU 容器训练实跑 ftflow-train:0.1（CPU torch + CDI 注入）——VRAM
  1779 MiB 来自 GPU 镜像轮（exp-005，前一轮 GUI 派发）；如需 GPU 满速把
  `runtime.image` 换 `ftflow-train-gpu:0.1`。
