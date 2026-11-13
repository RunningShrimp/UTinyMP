REQ: REQ-DATA-102

# ADR-0018 build_data split strategy 扩展（random/stratified/temporal/by_source）

- 状态：已接受（2026-11-13）
- 决策者：rs + AI 审查
- 影响范围：`templates/project/build_data.py.tpl`（split 步骤）、`agent/proposals.py`（split_proposal）、`agent/apply.py`（PROPOSAL_KIND 放宽 + 构建后自动审计）、`agent/tools.py`（data.split.propose / data.apply / audit.run）、契约测试 `tests/test_build_data_split.py`；生成物契约（AGENTS §3.6）随之扩展
- 相关：AGENTS §3.2 #4（破坏性 schema 变更走 ADR + 版本 + 迁移）、§3.6 生成物契约、02-data §4（划分设计）、00-overview §4.5（Spec 变更清单 split 行）、REQ-DATA-102~105

## 背景

`build_data.py` 的 split 步骤目前只有随机 shuffle（seed 默认 42）。对话式数据阶段（02-data §4）需要按数据形态选策略：类别型数据要分层（stratified）、时序数据要按时间切头尾（temporal）、多来源数据要整组切分防来源泄漏（by_source）。split 参数写进 Spec 的 `data.pipeline`（`PipelineStep.params` 是自由 dict，Spec schema 本身不用改），真正变的是**生成物契约**：`build_data.py` 对 split 参数的解释与 `dataset.yaml` 的记录口径——按 §3.2 #4 必须先立 ADR 并配契约测试。

被否方案：独立切分器（新脚本/新步骤接在 split 之后）——切分本来就是 split 步骤的职责，另立切分器会出现两条切分路径与两份 dataset.yaml 口径（违反 §3.2 #2 执行逻辑一处），且旧工程与新工程行为分叉；把策略做进 core 再由平台代跑——违反生成物自包含（G1/G5），切分必须跟工程走。

## 决策

- **split 步骤参数扩展**（全部进 split 步骤的 `with`，缺省合法、向后兼容）：
  - `strategy: random|stratified|temporal|by_source`，缺省与显式 `random` 均走**现有随机路径，与旧版逐字节等价**（同 seed 同输入输出一致）——迁移零负担：旧工程不含 `strategy` 键，行为不变，不需要迁移函数；
  - `ratios: {train, valid, test}`（和=1，浮点容差 1e-6），缺省退回旧参数口径（只认 `train`/`valid`，test 按余量推导）；给了 `ratios` 则三段比例显式化；
  - `key_field`：stratified/temporal/by_source 必填，缺失时构建退 2（EXIT_CONFIG）；点号路径取嵌套字段，**深度上限 3，与画像 MAX_DEPTH=3 对齐**（开放问题 #7 按此裁决：不支持更深的嵌套，取不到值的行落 `""` 组、不崩不丢行）；
  - `seed` 保持参数（默认 42），四种策略共用。
- **四策略算法**（一行话口径，契约测试逐条覆盖）：
  - `random`：现状——seed 洗牌后按比例切三段；
  - `stratified`：按 key_field 值分组，组内 seed 洗牌按比例切，各段按组合并（每个 key 的分布在三段中保持一致）；
  - `temporal`：按 key_field 排序（数值列数值序、其余字符串序）切头中尾，train 在前、test 在后，不洗牌；
  - `by_source`：按 key_field 值整组切分（组不跨段，防来源泄漏）：seed 洗组序后贪心装入目标比例最欠的段。
- **构建键与版本**：`build_key` 已把整条 pipeline（含 split 的 `with`）序列化进哈希——strategy/key_field/ratios 任一变化即新构建键、新 `datasets/processed/vNNN`；同参数重跑仍命中缓存（REQ-DATA-105）。`dataset.yaml` 增记 `split` 段（strategy/key_field/ratios），`seed` 字段保持不变。
- **提案与执行**：`proposals.split_proposal` 产出 `proposals/split-v1.yaml`（kind=`SplitProposal`，steps 只含 split 步骤参数）+ diff；`apply.PROPOSAL_KINDS` 放宽为 `{"CleaningProposal","SplitProposal"}`。SplitProposal 落 Spec 的语义是**替换现有 pipeline 的 split 步骤**（其余步骤原样保留）——CleaningProposal 仍是整条管线替换，两种 kind 各有唯一合并语义。
- **构建后自动审计（fail-closed）**：`apply.execute_apply` 在构建退出码 0 后自动跑 `audit.audit_overlaps(project_dir, require_splits=True)`，结果写 `reports/leakage.json` 并入审计行；重叠≠0 或缺分片 → 执行标 failed、退出码 11（R2），审计行带重叠条数、样例（prompt 截 120 字）与建议（去重/换 seed/改 ratios/换 strategy）。审计不过不产出「可发布」状态：快照（`agent/snapshots/<id>/`）照常留存，回退 = 用快照恢复或重新 publish 指定 vNNN。

## 后果

- 旧工程零影响：不含新键的 split 与旧版逐字节等价（契约测试以「旧算法对照实现」逐字节断言）；新参数只在提案确认后才进 Spec。
- `dataset.yaml`/`data_quality.json` 多一个 `split` 段：消费方（train recipe、verify）只读 `hashes`/`splits` 计数，不受影响；schema 快照不涉 Spec 变更（`PipelineStep.params` 本是自由 dict）。
- apply 失败语义变宽：构建成功但审计不过也标 failed（退 11）——调用方（CLI/API）需把 11 当「数据不就绪」而不是「构建崩溃」；这与 `ftflow audit` 既有退出码一致。
- LLM 模式的策略推荐（按画像字段类型自动选 strategy）不在本 ADR 范围，随开放问题 #9（11b+）另议。

## 附带裁决（02-data 开放问题 #6/#8）

- **#6 ModelScope 元数据覆盖率**：检索层拿不到 license/行数时，候选**标 `license: unknown`、`requires_confirm: true` 强确认，不过滤**（`agent/search.py`）。理由：unknown 过滤会把「元数据缺失」误判成「许可证有问题」，静默丢掉可用数据；强确认把判断留给人（§3.5 #3 三档里的可逆写+审计），勾选后 license 原样带入 collect.yaml，审批仍由 collect 的既有阈值拦截。
- **#8 workspace 级数据集缓存与 G3/G5**：缓存仅作**下载加速**，落 `<workspace>/cache/datasets/<sha256(来源标识)[:16]>/`（`cache/` 已在 WORKSPACE_DIRS），命中后**拷贝**进工程 `datasets/source/<id>/`——工程内仍是完整拷贝，不引用、不软链，移走平台目录照常能跑（G3/G5 不破）；审计行记 `cache_hit`。缓存命中前按 sha256 校验缓存完整性，损坏按未命中处理重新下载。
