REQ: REQ-OPS-006

# ADR-0020 远端自愈后的配方漂移口径（collect 回收冲突）

- 状态：已接受（2026-11-14）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/deploy/orchestrate.py`（重派编排，本批）、`deploy/dispatch.py` 的 `collect` 报告（记 `recipe_drift` 一行，接线批）、`supervisor/recovery.py`（既有白名单自愈，不改）
- 相关：05-ops §4（修复分级与落点 R7）、开放问题 #4 升格、REQ-OPS-006；AGENTS §3.2 #1（Spec 是唯一事实源）、§2.6 R7/R8、§3.6（配方是 Spec 的渲染物）

## 背景

白名单自愈（`recovery.apply_plan`）改的是**本机工程**的 Spec 与全部配方渲染物。远端任务派发时 `sync_project` 把当时的 Spec 与配方拷到目标机 run 目录，远端进程读的是那份拷贝。自愈改了本机之后产生一个歧义：远端 run 目录里的旧配方与本机新 Spec「不一致」，这算不算漂移？collect 回收产物时按 manifest+sha256 拉文件，如果连远端配方一起收，sha256 必然与本机不一致，会被误判成手改冲突。

## 决策

- **本机 Spec 是唯一事实源**：远端白名单自愈改的是本机工程 Spec，重派（新一次 dispatch）按新 Spec 渲染新配方自然生效；远端 run 目录里的配方只是当次运行的渲染物快照，不是要被「同步」的对象。
- **collect 不收远端配方、不做入库对比**：回收只收产物五件套（summary/error/adapter/checkpoint/训练 CSV 等按 manifest 的 artifacts 清单）；远端 run 目录的 `recipe.yaml`/`project.yaml` 不拉回、不与本机 diff、不覆盖本机任何文件。
- **漂移只记一行供追溯**：collect 时如需留痕，在 collect 报告里记一行 `recipe_drift`（远端配方 sha256 与本机当前配方 sha256 是否一致 + 两边路径），仅作审计线索；它**不是**错误，不改变 collect 的退出码与终态判定（退出码只由远端真实退出码决定，REQ-OPS-004）。
- **在跑进程零触碰（REQ-OPS-006）**：自愈前后，崩溃前那个进程的 cmd.json 凭证不变；新进程按 before/after 新值起跑；旧进程无任何信号送达。与本地路径共用 `worker._recover`（零改动），远端路径由重派承载——修复只影响**下一轮**渲染物（R7）。

### 被否方案

- **远端配方回写本机**：把远端当事实源会把「自愈改过的旧参数」盖回新 Spec，下一次重派悄悄退回旧超参，违反 Spec 单一事实源（§3.2 #1）与 R8（续训不改超参的比对基线会乱）。
- **双向合并**：需要字段级合并策略与冲突 UI，白名单只有三个键、改动方向单一（永远从本机流向远端），合并是没有任何场景需要的复杂度（AGENTS §5.1 第 6 步判据不满足）。

## 后果

- collect 语义不变：manifest+sha256 校验只对产物，配方缺席不报冲突；`recipe_drift` 行是增量字段，消费方按缺省处理。
- 「远端配方与本机不一致」从此不是问题状态：重派是唯一的远端配置更新通道，删远端 run 目录再重派即可对齐，不需要任何同步工具。
- 落地位置：`recipe_drift` 一行在 `deploy/dispatch.collect` 的返回/报告里加（接线批），本批 ADR 只定口径；`orchestrate.deploy` 的重派路径不读远端配方。
