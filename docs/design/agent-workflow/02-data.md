# 阶段 2 · 任务拆解、数据集搜索与 train/eval/test 划分（设计稿 · 待评审）

> 日期 2026-11-12｜上游：[00-overview.md](00-overview.md)｜验收编号：REQ-TASK-001、REQ-DATA-101~105（见 §8）
> 边界前提：数据 Agent 出提案只写 `agent/`（§6.7 #7）；执行已批准提案经 `apply.py`（#8）——本设计精确沿用这个两段式。

## 1 现有能力与缺口（探查结论）

**已有（复用为主）：**

| 能力 | 位置 | 事实 |
| --- | --- | --- |
| 提案（只写 proposals/，不写 datasets/、不执行清洗、rule 模式无 LLM 也出结论） | `src/ftflow/agent/proposals.py` | 产出 `schema-v1.yaml`、`cleaning-v1.yaml` + `.diff`，每条带证据路径 |
| 唯一执行入口（确认→快照→改 Spec→重渲染→跑构建→记审计，拒绝也记审计） | `src/ftflow/agent/apply.py` | 快照落 `agent/snapshots/<proposal_id>/`，审计落 `agent/audit/<name>.jsonl`（`core/workspace.py` 的 `agent_home` 族） |
| 收集（local/http/modelscope 三类来源；>2 GB、付费、体积未知 → `--approve`，退出码 6；带 license/paid 字段登记；跨来源重复率只报不删） | `src/ftflow/agent/collect.py` | 落 `datasets/source/<id>/`，写 `sources.lock`、`manifest.yaml`、`reports/collect.json` |
| 导入（jsonl/json/csv → chat JSONL → `datasets/source/raw.jsonl`，覆盖前快照 `datasets/source/vNNN/`） | `src/ftflow/core/importer.py` | sources.lock 唯一写入口 |
| 画像（字段/长度/token/质量统计 + 证据锚点 first_line） | `src/ftflow/core/profile.py` | 写 `reports/profile.json`、`reports/generation.md`，本身只读数据 |
| 重叠审计（exact + 8-gram Jaccard≥0.8；缺分片/空/坏行 fail-closed 退 11，解析失败退 3） | `src/ftflow/core/audit.py` | 查 `datasets/validated/{train,valid,test}.jsonl` |
| 数据管线与版本化（inspect→normalize→dedupe→quality_filter→split；不可变 `datasets/processed/vNNN/` + dataset.yaml 记 build_key/parent/seed/hashes；同构建键命中缓存；publish 同步 `datasets/validated/`） | `templates/project/build_data.py.tpl` | split 仅随机 shuffle（seed 默认 42） |
| 审计入口 | `ftflow audit`（`cli/main.py`） | 独立命令，**未接线到构建后自动执行** |

**缺口：** ① 无任务拆解/计划产物；② 无数据集搜索（collect 只按清单收，没有候选发现与评分）；③ split 无分层/按时间/按来源策略；④ 构建后不自动跑重叠审计；⑤ 无对话式的候选勾选与确认流。

## 2 任务拆解与规划（planner）

新增 `src/ftflow/agent/planner.py`，与 proposals 同风格：**只写 workspace，不进生成工程**。

- **产物**：`agent/<name>/plans/plan-vNNN.yaml`，kind=`TaskPlan`，mode=`rule`（无 LLM key 用模板骨架 + goal 关键词填槽位；LLM 模式顺延，双路径与 proposals 一致）。结构：`metadata`（goal、status: draft|confirmed|superseded）+ `stages[]`，每阶段含 `id`、`title`、`depends_on`、`actions`（映射到 agent 工具）、`acceptance`（GWT 句式）、`req_id`（`REQ-TASK-001` 风格，测试名与验收记录引用同一 ID，§6.2）。固定五阶段骨架：任务澄清 → 数据获取 → 画像与提案 → 划分与审计 → 数据就绪。
- **落盘与展示**：CLI `ftflow agent plan <name>` 文本输出；API `GET /plans/{id}`；GUI 渲染阶段卡片（当前阶段高亮，依赖未满足的置灰）。展示组件只做渲染，判定在 agent/core（§4 #11）。
- **变更**：对话中改诉求 → `plan.revise` 产出 plan-vNNN+1 与相对旧版的 unified diff（复用 `proposals._write_diff` 模式），旧版标 `superseded`；用户确认（`/plans/{id}/confirm`，可逆写+审计）后新版生效；已执行阶段凭产物 ID 引用不重跑。未经确认的新计划不替换 active plan。

## 3 数据集搜索设计

新增 `src/ftflow/agent/search.py`。搜索是**只读动作**：只拉元数据，不落任何数据文件——数据落地一律走 collect.py 的既有通路，精确保持 §6.7 第 7/8 条两段式。

- **来源分层**：① 用户上传/本地路径——直接构造成 `SourceSpec(type=local)`（复用 `collect.SourceSpec`），体积本地可算；② workspace 已有——扫描各工程的 `datasets/source/manifest.yaml` + `sources.lock` + `reports/profile.json`（行数、质量摘要现成）；③ 公共源——ModelScope datasets 检索 API（平台已用其 CLI 拉取，`collect._collect_modelscope`）；HuggingFace 检索仅在本机网络可达时启用并明确标注，目标机连不上 huggingface.co 的事实写进候选卡片（`reachable: local-only`），下载通路仍以 ModelScope 镜像优先。
- **工具 `data.search`**：输入 `{query, task_type, scope[]}`，输出候选列表。query 由 goal 关键词 + 任务类型槽位确定性构造（rule 模式）；评分四维并给加权总分：任务匹配度（关键词/描述重合度，LLM 模式可换语义相似）、许可证（allow/deny 清单，unknown 视为需确认）、规模（行数/字节 vs 计划目标量级）、质量信号（下载量、最近更新、官方标记）。
- **候选卡片**：写 `agent/<name>/search/candidates-<ts>.yaml`（id、来源、license、估算体积、评分与各维分、证据链接）。GUI 展示卡片，用户勾选；勾选结果与划分提案参数（ratios/strategy/key_field/seed）均可在 GUI 表单直接修改（06 稿 D5：GUI 全量呈现），与对话内修改等效、同走审批与审计。勾选 → `data.select` 生成 `datasets/source/collect.yaml`（**沿用现有收集清单格式**，license 从卡片带入）→ 交给既有 `collect.collect_sources`。
- **下载与合规**：体积上限沿用 `SIZE_LIMIT_BYTES=2GB` 与 paid/未知体积审批；license 记进 `sources.lock`/`manifest.yaml`（已有字段）；缓存层 `<workspace>/.cache/datasets/<sha256-prefix>/`，collect 命中缓存不重复下载（新最小逻辑，collect.py 加一个查缓存分支）。

## 4 train/eval/test 划分设计

**不新建切分器**——切分本来就是 `build_data.py` 的 split 步骤，走既有两段式：

- **提案段**：`proposals.py` 增加 `split_proposal(project_dir)`，写 `proposals/split-v1.yaml`（kind=`SplitProposal`，steps 只含 split 步骤参数）+ diff。参数扩展：`ratios`（默认 train 0.9/valid 0.05/test 0.05，与现模板一致）、`strategy: random|stratified|temporal|by_source`、分层/时间/来源键 `key_field`、`seed`。strategy 是对 `build_data.py.tpl` 的生成物契约变更：走 §3.2 #4（ADR + DSL 版本 + 迁移 + 契约测试），旧参数 `strategy: random` 与现行为逐字节等价。
- **执行段**：`apply.py` 已能把 steps 写进 `data.pipeline` 并跑构建，`PROPOSAL_KIND` 从单一 `"CleaningProposal"` 放宽为 `{"CleaningProposal","SplitProposal"}`（最小改动）。划分即产出新版本：split 参数变 → build_key 变 → 新 `datasets/processed/vNNN`（dataset.yaml 自动记 parent/seed/build_key/hashes，满足 §6.7 #2 输入版本/参数/哈希可溯）。eval 只读隔离不新增机制：valid/test 落 `datasets/validated/`，R2 + `ftflow audit` 是既有发布门。
- **审计衔接**：`apply.execute_apply` 在构建退出码 0 后追加调用 `audit.audit_overlaps(project_dir, require_splits=True)`，结果写 `reports/leakage.json` 并并入本次审计记录；重叠或无法核查（退 11）→ 执行标 `failed`，把重叠条数、样例、建议（去重参数/换 seed/改 ratios）回填对话与提案 yaml。fail-closed 语义不变：缺 test 分片也说不出「没有重叠」。
- **回退**：快照已有（`agent/snapshots/<id>/` 留旧 Spec+旧 validated），数据版本不可变——回退 = 把指定 vNNN 重新 publish，不改历史。

## 5 权限与审批点（三档，§3.5 #3 / R4）

| 动作 | 档位 | 依据 |
| --- | --- | --- |
| plan.create/revise、data.search、读画像/版本 | 只读自动 | 只写 workspace 的 plans/search 目录，不碰 datasets/ |
| plan.confirm、candidate 勾选（生成 collect.yaml） | 可逆写自动 + 审计 | 只写 workspace |
| data.collect（≤2 GB、非付费、体积已知） | 可逆写自动 + 审计（collect 已写 agent/audit） | 落 `datasets/source/<id>/`，可删可重收 |
| data.collect（>2 GB / paid / 体积未知） | R4 审批 | 现有 `plan_collect` 已拦截，退 6 |
| data.split 提案执行（apply，改 Spec + 重建版本） | 交互确认（或 `--yes`）+ 审计 + 快照 | apply 现有流程 |
| 删数据版本 / 付费批量生成 | R4 审批 | 版本不可变，删除属不可逆 |

## 6 接口与事件命名

- **API**（清单见总览 §4.3；名词复数 + 动作子资源；写操作带 Idempotency-Key，错误 RFC 9457）：`POST /projects/{name}/plans`、`GET /projects/{name}/plans`、`GET /projects/{name}/plans/{plan_id}`、`POST /projects/{name}/plans/{plan_id}/confirm`、`POST /projects/{name}/datasets/searches`（202）、`GET /projects/{name}/datasets/searches/{search_id}`、`POST /projects/{name}/datasets/searches/{search_id}/selections`、`POST /projects/{name}/datasets/collect`（202；需审批回 409 + 原因）、`POST /projects/{name}/datasets/splits`、`GET /projects/{name}/datasets/versions`、`POST /projects/{name}/audits`（202）。
- **Agent 工具**：`plan.create`、`plan.revise`、`data.search`、`data.select`、`data.collect`（包 `collect.collect_sources`）、`data.profile`（包 `profile.generate_profile`）、`data.split.propose`、`data.apply`（包 `apply.execute_apply`）、`audit.run`。
- **事件**（`<domain>.<subject>.<action>`）：`plan.task.created|confirmed|revised`、`data.search.started|completed`、`data.candidate.selected`、`data.collect.approval_required|completed`、`data.split.proposed|applied|rejected`、`audit.leakage.passed|failed`。载荷只放值类型与 ID（§3.4 #3）。

## 7 时序图

```mermaid
sequenceDiagram
  participant U as 用户(GUI/CLI)
  participant A as Agent(planner/search/proposals)
  participant X as 确定性执行(collect/apply/build_data)
  participant D as datasets/

  U->>A: 任务背景/诉求
  A->>A: plan.create → plans/plan-v001.yaml（REQ-ID+GWT）
  A-->>U: plan.task.created（阶段卡片）
  U->>A: 确认计划
  A->>A: data.search（本地/workspace/ModelScope，只读元数据）
  A-->>U: 候选卡片（license/体积/评分）
  U->>A: 勾选候选
  A->>X: data.collect(collect.yaml)
  alt >2GB 或付费
    X-->>U: R4 审批（退出码 6，未落一字节）
  end
  X->>D: datasets/source/<id>/ + sources.lock + collect.json
  A->>X: data.profile → reports/profile.json
  A->>A: data.split.propose → split-v1.yaml + diff
  U->>X: 确认提案（--yes / 交互）
  X->>X: 快照 → 改 Spec → 重渲染 → 跑 build_data
  X->>D: processed/vNNN（不可变）→ validated/ 同步
  X->>X: 自动 audit_overlaps → reports/leakage.json
  alt 重叠或分片缺失
    X-->>U: audit.leakage.failed（退 11，回填重叠样例）
  else 通过
    X-->>U: audit.leakage.passed，数据版本就绪
  end
```

## 8 验收判据（GWT）

1. **REQ-TASK-001** Given 用户给出目标 When `plan.create` Then `agent/<name>/plans/plan-v001.yaml` 落盘，五阶段齐全、每阶段有 REQ-ID 与 GWT 判据，事件 `plan.task.created`。
2. **REQ-DATA-101** Given 搜索选中单源 3 GB 的候选 When `data.collect` 未带审批 Then 退出码 6，`datasets/source/` 无新目录，审计记录含 `approval_required` 与体积理由。
3. **REQ-DATA-102** Given 切分提案被确认 When `data.apply` 构建退出码 0 Then 新 `datasets/processed/vNNN` 生成且 dataset.yaml 记 parent/seed/build_key，validated 同步，`audit_overlaps` 自动执行，审计记录含 leakage 结果。
4. **REQ-DATA-103** Given 审计发现 2 处重叠 When `data.apply` 结束 Then 退出码 11、执行标 failed、对话回填重叠条数与样例、`agent/snapshots/<id>/` 中旧 Spec 与旧 validated 可回退（旧版本仍可读）。
5. **REQ-DATA-104** Given `datasets/validated/test.jsonl` 缺失 When `audit.run` Then `ok=False`、退出码 11、理由写明缺分片——不许输出「没有重叠」。
6. **REQ-DATA-105** Given 同一源文件与同一 split 参数 When 重跑 `build_data` Then 命中构建键缓存，版本号与产物哈希不变。

## 9 开放问题（并入总览 §8）

总览 #6（ModelScope 元数据覆盖率）、#7（key_field 嵌套深度）、#8（workspace 缓存与 G3/G5）、#9（LLM 模式引入时机）。
