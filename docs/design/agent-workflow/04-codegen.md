# 阶段 4 · 训练代码生成 + 用户修改优化回路（设计稿 · 待评审）

> 日期 2026-11-12｜上游：[00-overview.md](00-overview.md)｜验收编号：REQ-EDIT-001~006（见 §8）
> 依据：§3.2「执行逻辑只存在一处」、§3.6 生成物契约（G1–G5、verify --standalone、再生成出 diff 不静默覆盖手改）、ADR-0004（提案/审计在 workspace 的 agent/，不入生成工程）。

## 1. 代码库探查：已实现与缺口

**已实现：**

| 能力 | 位置 | 现状 |
| --- | --- | --- |
| 纯函数渲染 | `src/ftflow/core/generator.py::render_files()` | Spec → 全部生成物内容（含同一 recipe 写两处：`train/recipe.yaml` + `recipes/llamafactory_sft.yaml`），不碰磁盘 |
| 再生成 diff | 同上 `plan_regeneration()` → `Regeneration(added/changed/unchanged)`；CLI `_cmd_regenerate` | changed 写 `<file>.ftflow-new` 不覆盖；**但只有提示用户手工 `diff -u`，无接受/拒绝/合并动作** |
| verify | `src/ftflow/core/verify.py::verify_project()` | SPEC + G1–G6，`split_notes()` 分阻断/提示；G4 里模板 hash 漂移已是 note 级（「旧模板集，跑 ftflow regenerate」），生成器版本不符是 error |
| 模板 hash | `generator.template_hash()`，写入 `ftflow.lock` 的 `templates.hash` | 现状定位是**诊断信息**：回答「这工程是不是当前模板生成的」，不阻断 |
| Spec 模型 | `core/spec.py`：`training.hyperparameters: dict`、`evaluation.metrics: list`、`data.pipeline`、`distill.teacher` | 超参/管线/评测指标/教师配置的源头都在 Spec |
| 工程自带 git | `core/vcs.py`：`save/commit_files/is_clean/pending_changes/files_changed_since/create_tag/restore_from_tag` | 生成即 git init，project summary 已带 `git_state=clean/dirty` |
| 审批-快照-审计范式 | `agent/apply.py`：改 Spec→重渲染→快照到 `agent/snapshots/`→审计 `agent/audit/<name>.jsonl` | 「Spec 是事实源，管线 YAML 是渲染物」的先例已有 |
| API | `api/app.py`：projects/jobs/runs/distill/targets | **没有**文件读写、diff、再生成、对话端点 |
| GUI | `web/src/` 仅 `App.tsx` + `MetricChart.tsx` | **没有**代码查看/编辑页 |

**缺口：** 文件级手改状态无持久化分类；对话式改码无提案/确认/落盘通路；Spec↔recipe 漂移检测无；非模板文件（用户新增）不入再生成视野（`plan_regeneration` 只遍历模板清单）。

## 2. 修改回路的统一模型

新模块 `src/ftflow/core/edits.py`，一个模块一个公共 API：改动登记与文件状态。

**改动来源三分类**（`EditSource`）：`agent`（对话改码）、`gui`（web 编辑保存）、`ide`（本地 IDE 改动，拉取式感知：调 `vcs.pending_changes()` + 与基线比对后补登记，不做文件系统 watch——单人场景 watch 是过度设计）。

**文件状态分类**（`FileState`，由 `edits.classify_files(project_dir)` 纯计算）：

- `generated_clean`：磁盘 == 基线 hash == 当前 Spec 重渲染结果；
- `generated_modified`：磁盘 != 基线（手改过）；
- `spec_ahead`：磁盘 == 基线但 != 新渲染（Spec 改了未再生成）；
- `diverged`：两者都变；
- `user_added`：不在可渲染集却存在的文件。

基线持久化在 `<workspace>/agent/edits/<name>/baseline.json`（文件 → 生成时写入的 sha256）。没有它，「手改过的内容」在 Spec 再变之后就无从重建，`.ftflow-new` 三方对比也没有 base。

**统一落盘 + 审计**：三种来源都收敛到一个入口 `edits.apply_edit(project_dir, file, new_content, source, actor, edit_id)`——api→core 一条路径（R3：agent 不自己写盘）。流程：写前快照（复用工程 git：`vcs.save()` 留底）→ 写入 → 复跑 verify → 成功则 `vcs.commit_files()` 落一个改动提交；失败则 `vcs.restore_from_tag()` 级回滚该文件。每条写 `agent/edits/<name>.jsonl`（格式沿用 `apply.py` 审计骨架）：`{edit_id, source, actor, file, diff_sha256, verify_passed, verify_report, applied_at}`。verify 报告落 `agent/edits/<name>/verify/<edit_id>.json`。改动日志与提案、审计同契约：在 workspace 的 `agent/`，不入生成工程（ADR-0004）。

## 3. 对话式修改设计

新模块 `src/ftflow/agent/code_proposals.py`（与 `proposals.py` 平级）。提案落 `agent/proposals/<name>/code-v1-<id>.diff` + 同名 `.yaml` 元数据，复用内容寻址 `_proposal_id()`。

**路由规则**（`route_intent(intent) -> EditRoute`，`EditRoute ∈ {spec_field, file_edit}`）：

| 判断 | 路由 | 例子 |
| --- | --- | --- |
| 诉求可映射到 Canonical Spec 已有字段 | `spec_field`：改 `project.yaml` → 再生成，**不直改生成物** | 「epochs 改 5」「lr 调 2e-5」「cutoff_len 1024」「评测加 loss 指标」「换教师模型」 |
| 诉求是代码逻辑，Spec 无对应字段 | `file_edit`：出代码 diff | 「eval.py 加 per-class F1」「build_data.py 换 minhash 去重」 |

依据：§3.2「执行逻辑只存在一处」+ `apply.py` 先例。映射表显式化为常量 `SPEC_PARAM_MAP`（如 `training.hyperparameters.epochs → num_train_epochs`），现在散在 generator 的占位符里，抽出来给路由与漂移检测共用。

**文件权限清单**（agent 提议范围）：

- 允许提议：`eval.py`、`build_data.py`、`serve/app.py`、`train/train.py`、`distill/prompts/*`、`distill/tasks/*`、`requirements.txt`/`README.md`/`launch.sh`（G2/G4 verify 兜底）；
- 禁改（`edits.FORBIDDEN_FILES`，落盘入口硬拦，退明确错误码）：`ftflow.lock`、`.git/**`、`datasets/processed/**`、`datasets/validated/**`（不可变版本）、`experiments/**`、`artifacts/**`、`reports/**`（运行产物）；
- `project.yaml`、`train/recipe.yaml`、`pipelines/data_pipeline.yaml` 不进白名单直改——命中的诉求一律路由 `spec_field`。

**提案者接口**：`core` 定义 `CodeChangeProposer` Protocol；v1 实现规则版（只覆盖 `spec_field` 路由的参数替换类诉求，与数据 Agent「不联网不调 LLM」同风格），LLM 版由外层 agent 通过 API 提交 diff（见开放问题）。

**完整流程**：自然语言诉求 → `route_intent` → 定位目标文件 → 产出 unified diff → **先在临时副本上预检**（`verify_project()` 在 diff 应用后的副本跑；standalone G5 已含跑 `build_data.py`）→ 通过才生成对话确认卡片 → 用户确认（可编辑 diff 后再确认）→ `edits.apply_edit(source="agent")` → 结果与 verify 输出回填对话。预检不过的提案不进确认队列，直接带问题清单回对话。

## 4. 手改保护与再生成

`_cmd_regenerate` 升级为按 `FileState` 分档，命名 `regenerate.resolve`（新增 API `POST /projects/{name}/regenerate/resolve`，逐文件带 `RegenerationResolution ∈ {accept_new, keep_mine}`）：

- `generated_clean` 且渲染变 → 直接覆盖（无信息损失）；
- `generated_modified` → 写 `.ftflow-new`，出**三方 diff**（base=baseline 记录的内容，theirs=新渲染，ours=磁盘），进警告清单；`accept_new` 前必须人工确认（丢弃手改 = 破坏性，走 §2.6 R4 精神）；`keep_mine` 则文件标记 `adopted`（退出模板追踪，此后再生成永不出现在 changed 里，只在 lock note 里提示模板已更新）；
- `user_added` → 永不触碰，列清单。

`ftflow.lock` 按现状设计：归生成器独占（任何 `apply_edit` 请求对 lock 直接拒绝），`templates.hash` 继续做诊断 note；`keep_mine` 的文件多时，note 文案升级为点名文件清单。merge 场景留给用户在 IDE 手工做（`.ftflow-new` 文件保留在场），平台不做自动三方合并——单人场景自动合并的错误比手工合并的成本高。

## 5. Spec 与代码漂移检测

新模块 `src/ftflow/core/drift.py`：`detect_drift(project_dir) -> DriftReport`。方法：读磁盘上的 `train/recipe.yaml` / `recipes/llamafactory_sft.yaml` / `pipelines/data_pipeline.yaml` / `distill/teacher.yaml`，按 `SPEC_PARAM_MAP` 逐 key 与 `render_files(spec)` 渲染结果比对，输出字段级漂移清单（JSON Pointer + 双方值），API `GET /projects/{name}/drift`。

处理二选一（`POST /projects/{name}/drift/resolve`）：

- `code_wins`：解析手改值回写 `project.yaml` 对应字段 → 再生成覆盖该文件（手改内容无损迁移进 Spec）；
- `spec_wins`：按 Spec 再生成（手改丢弃，需确认）。

触发时机：打开工程代码页、`drift` 查询、训练前预检（复用 runner 预检链）三处拉取式检查；发现漂移只在对话/页面提示，不阻断读操作。

## 6. GUI 形态

**产品要求（06 稿 D5）：GUI 可读可改是既定需求，不是可选项**——对话与配置产生的一切在 GUI 都能读取与修改。在此前提下按验证成本分两步实现：

- **v1（覆盖「配置类」修改）**：① 配置页全量读写——`project.yaml` 各段（task.brief / data / training / evaluation 等）以表单呈现当前生效值，标注来源（推荐值 / 用户改选 / 手改漂移），保存走 `patch_spec` + 再生成，与对话修改等效；② 代码只读视图 + 文件树（FileState 徽标）；③ `EditConfirmCard` 支持**编辑后确认**（在 diff 上改完再落盘，仍走预检 + 审计）——对话产生的代码修改在 GUI 可读可改即由此保证。原 v1 只读的理由依然成立：落盘必须过 verify + 审计，自由保存要么绕过确认流、要么每次保存付 standalone verify 成本；引 Monaco/CodeMirror 按 R4 属新依赖需审批。
- **v1.5（覆盖「代码类」修改）**：白名单文件的内嵌受控编辑器（CodeMirror），保存即走 `apply_edit` 预检流程——不提供绕过 verify 的自由保存；编辑范围受 §3 文件权限清单约束。

页面 `ProjectCodePage`：文件树（带 FileState 徽标）→ 代码视图；`.ftflow-new` 与漂移用统一 diff 视图。组件 `EditConfirmCard`：diff 正文 + 预检 verify 结论（分组 PASS/FAIL，复用 `summarize()` 结构）+ 确认 / 编辑后确认 / 拒绝按钮；拒绝即提案关闭留审计。

## 7. 时序图（对话改码全流程，含 verify 失败回滚）

```mermaid
sequenceDiagram
    actor U as 用户
    participant API as api/app.py
    participant AG as agent/code_proposals.py
    participant ED as core/edits.py
    participant VF as core/verify.py
    participant FS as 工程目录(git)

    U->>API: 「eval.py 加 per-class F1」
    API->>AG: route_intent → file_edit
    AG->>AG: 产出 unified diff（白名单校验）
    AG->>VF: 临时副本预检 verify_project
    alt 预检失败
        VF-->>U: 问题清单，提案不入确认队列
    else 预检通过
        VF-->>U: EditConfirmCard（diff+PASS）
        U->>API: 确认（或编辑后确认）
        API->>ED: apply_edit(source=agent)
        ED->>FS: vcs.save 留底 → 写入 → commit
        ED->>VF: 完整 verify_project
        alt verify 失败
            ED->>FS: 回滚该文件至改动前
            ED-->>U: 失败原因 + verify 报告路径，审计记 verify_passed=false
        else verify 通过
            ED-->>U: 生效 + edit_id + 提交 hash，审计入 agent/edits/<name>.jsonl
        end
    end
```

`spec_field` 路由把前四步换成：改 `project.yaml` → `plan_regeneration` → clean 文件直接覆盖 → verify → 回填。

## 8. 验收判据（GWT）

1. **REQ-EDIT-001**：Given 用户手改 `eval.py` 后跑 `ftflow regenerate`，When 再生成完成，Then `eval.py` 原内容不变、生成 `eval.py.ftflow-new`，且文件状态为 `generated_modified`。
2. **REQ-EDIT-002**：Given agent 提案的 diff 预检 verify 存在 error 级 Issue，When 用户查看对话，Then 该提案不出现在可确认队列，`agent/edits/<name>.jsonl` 无对应落盘记录。
3. **REQ-EDIT-003**：Given 用户在对话确认一个 file_edit 提案，When 落盘后完整 verify 失败，Then 文件回滚到改动前、对话收到失败原因与报告路径、审计记 `verify_passed=false`。
4. **REQ-EDIT-004**：Given agent 收到「改 ftflow.lock」或「改 datasets/validated/ 下文件」诉求，When 走 `apply_edit`，Then 被拒并返回禁改清单错误，磁盘无变化。
5. **REQ-EDIT-005**：Given 用户手改 `recipe.yaml` 的 `num_train_epochs=5` 而 Spec 仍为 3，When 打开 drift 报告，Then 给出字段级漂移与 `code_wins/spec_wins` 两个动作；选 `code_wins` 后 Spec 的 epochs 变为 5 且文件状态回到 `generated_clean`。
6. **REQ-EDIT-006**：Given 对话说「把 epochs 改成 5」，When 路由完成，Then 走 `spec_field`（改 project.yaml + 再生成），`train/recipe.yaml` 与 `recipes/llamafactory_sft.yaml` 两处同步更新，无一处在代码侧直改。

## 9. 开放问题（并入总览 §8）

总览 #13（LLM 接入点）、#14（evaluation.metrics 参数化）、#15（双 recipe 收敛，需 ADR）、#16（apply_edit 并发 flock）；`keep_mine` 后的模板升级迁移向导。
