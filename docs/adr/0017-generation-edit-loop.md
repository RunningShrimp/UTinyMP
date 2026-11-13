REQ: REQ-EDIT-001~006

# ADR-0017 生成物修改回路：edits 基线、FileState、统一落盘与禁改清单

- 状态：已接受（2026-11-13）
- 决策者：rs + AI 审查
- 影响范围：`core/edits.py`、`core/drift.py`、`core/generator.py`（SPEC_PARAM_MAP）、`agent/code_proposals.py`、`agent/tools.py`（code.propose/code.apply）、`agent/planner.py`（对话改码路由）、`tests/test_edits.py`、`tests/test_drift.py`、`tests/test_code_proposals.py`；修订 AGENTS §3.6 生成物契约的「再生成」语义（出 diff 不覆盖手改 → 按 FileState 分档 + resolve）
- 相关：ADR-0004（提案/审计在 workspace 的 agent/，不入生成工程）、ADR-0015/0018（Spec 与生成物扩展先例）、AGENTS §3.2 #2（执行逻辑只存在一处）、§3.5（Agent 边界）、§2.6 R3/R4/R5、04-codegen §2~§5、00-overview §8 开放问题 #13~#16

## 背景

生成工程允许用户在 IDE 手改（04-codegen §1 的既定缺口）：文件级手改状态无持久化分类（没有基线，「手改内容」在 Spec 再变之后无从重建，三方 diff 也没有 base）；对话式改码无提案/预检/确认/落盘通路；Spec↔recipe 漂移检测无；`plan_regeneration` 只出 `.ftflow-new` 与提示，无接受/拒绝动作。

被否方案（总述）：**文件系统 watch**（单人场景过度设计，改为拉取式：`vcs.pending_changes()` + 与基线比对补登记）；**自动三方合并**（单人场景自动合并的错误比手工合并的成本高，merge 留给用户在 IDE 做，`.ftflow-new` 保留在场）；**把基线记进生成工程的 git tag**（git 里已有历史，但「生成时的内容」需要 O(1) 读取的文件→hash 映射供纯函数分类，扫 git 历史重建既慢又依赖 git 可用）。

## 决策

### 1. 基线：`<workspace>/agent/edits/<name>/baseline.json`

文件 → 生成/再生成当时写入的 sha256。落 workspace 的 `agent/` 不入生成工程（ADR-0004 同款）。`edits.baseline_init(project_dir)` 在生成与再生成时调用（本批提供函数与单测，generator 调用点接线归下一批）；`apply_regeneration`（再生成落盘）成功后同步刷新其文件的基线条目。**apply_edit 不刷新基线**：对话/GUI 改码的内容同样视为手改（不再等于生成产物，分类回到 generated_modified），受 spec_wins 确认保护——若改码也刷新基线，「基线≠渲染」就无法区分「Spec 前进」与「文件被改过」，spec_ahead 会误覆盖手改内容。

### 2. 文件状态：`FileState` 五分类（`edits.classify_files` 纯计算）

`generated_clean`（磁盘==基线==当前 Spec 重渲染）、`generated_modified`（磁盘≠基线，手改过）、`spec_ahead`（磁盘==基线但≠新渲染，Spec 改了未再生成）、`diverged`（两者都变）、`user_added`（不在可渲染集却存在的文件，永不触碰）。基线缺失时按保守口径：磁盘≠渲染一律 generated_modified（宁可误报「手改」也不静默覆盖）。

### 3. 统一落盘入口：`edits.apply_edit`（R3：agent 不自己写盘）

改动来源 `EditSource ∈ {agent, gui, ide}` 都收敛到这一个入口。流程：**写前 `vcs.save()` 留底 → 写入 → `verify_project` → 成功 `vcs.commit_files` + 审计行；失败回滚该文件**。审计行落 `agent/edits/<name>.jsonl`：`{edit_id, source, actor, file, diff_sha256, verify_passed, applied_at, commit, verify_report}`；verify 报告落 `agent/edits/<name>/verify/<edit_id>.json`。

- **并发（开放问题 #16 裁决：复用 locks）**：`locks.acquire(root, ("edit:<name>",))` per-project flock（`core/locks.py` 既有 flock 语义，不新增锁实现）；同工程并发落盘第二方退 17。
- **回滚口径（等价最小实现，偏离原文处）**：04-codegen §2 写「`vcs.restore_from_tag()` 级回滚」；实现为**内存留底的单文件写回**（改动前内容已在手，写回即可），不用 `restore_from_tag`——它恢复整棵工作树，会把本次改动之外的状态一并卷入；单文件回滚语义更窄、更可预期。审计行照记 `verify_passed=false`。
- **禁改清单 `FORBIDDEN_FILES`（落盘入口硬拦，退 2）**：`ftflow.lock`、`.git/**`、`datasets/processed/**`、`datasets/validated/**`（不可变版本）、`experiments/**`、`artifacts/**`、`reports/**`（运行产物）。`ftflow.lock` 归生成器独占；`patch_lock` 的 runtime 段同步是唯一例外（既有行为不变）。
- **非成员文件的路由约束**：`project.yaml`、`train/recipe.yaml`、`recipes/llamafactory_sft.yaml`、`pipelines/data_pipeline.yaml` 不进 agent 提议白名单——命中的诉求一律路由 `spec_field`（§3.2 执行逻辑只存在一处）；`apply_edit` 层不做第二道拦截（白名单归 route_intent 管口径）。
- **外部改动感知（拉取式）**：`edits.record_external_changes` 调 `vcs.pending_changes()` 与基线比对后补登记审计行（`verify_passed=null`：手改未验证），不做 watch。

### 4. 多文件再生成走「一批一验」：`edits.apply_regeneration`

`spec_field` 执行与 drift resolve 都是「改 project.yaml → 再生成 N 个文件」：不逐文件走 apply_edit（中间态可能 verify 不过、N 次 G5 成本不可接受），而是**一个批次一次留底 → 一次写入 → 一次 verify → 一次 commit**，逐文件审计行共享同一 edit_id。手改文件（generated_modified/diverged）不直接覆盖，写 `<file>.ftflow-new` 进 pending 清单（REQ-EDIT-001 不破坏）。

### 5. SPEC_PARAM_MAP 放 generator（归属裁决）

`generator.SPEC_PARAM_MAP`：Spec JSON Pointer → recipe yaml 键的直接映射（epochs→num_train_epochs、lr→learning_rate、batch_size→per_device_train_batch_size、grad_accum→gradient_accumulation_steps、cutoff_len→cutoff_len、model.id→model_name_or_path、steps[0].task→stage）。放 generator 的理由：它是配方模板占位符（`_recipe_values` 同族）的投影，模板改键它必须跟着改，放一起才能一眼对上；drift 检测与 route_intent 都只是消费方。method→finetuning_type/quantization_bit 是派生关系不是拷贝，沿用既有唯一映射函数 `recipe_method`（漂移检测与回写用其逆变换），不进本表。

### 6. 对话式改码（agent/code_proposals.py）

- **路由 `route_intent`**：命中 SPEC_PARAM_MAP 字段词（改/调/设 + 字段词 + 值）→ `spec_field`（改 project.yaml → 再生成，不直改生成物）；否则代码类诉求 → `file_edit`。规则表确定性、宁缺毋滥，未命中走既有 off_topic。
- **提案**：定位目标文件 → unified diff → **临时副本预检 `verify_project`** → 预检过才进确认队列；不过则带问题清单返回，提案标 `preflight_failed` 不入队列，`agent/edits/<name>.jsonl` 无落盘记录（REQ-EDIT-002）。提案落 `agent/proposals/<name>/code-v1-<id>.diff` + 同名 `.yaml` 元数据（内容寻址 id 同 proposals.py）；元数据带 `contents`（逐文件完整新内容），落盘从元数据读，不逆向解析 diff——这也是「编辑后确认」（04 §6 EditConfirmCard）将来更新提案的写入口。
- **外部 diff 提交（开放问题 #13 裁决）**：`propose_code_change(new_contents=...)` 是外层 agent 经 API 提交 diff 的注入点；规则模式自己**不编造代码**——file_edit 诉求无外部内容时，产出 `awaiting_edit` 提案（contents=当前内容、diff 正文为说明注释、预检跑在无改动副本上），等人在卡片上编辑后再确认，与 proposals.py「diff 为空写注释行」同款诚实口径。
- **落盘 `apply_proposal`**：逐文件走 `edits.apply_edit`（L3，kind=code 审批）；任一文件 verify 失败 → 已落盘文件整体回滚（`edits.revert_edits` 写回改动前内容，不复跑 verify——恢复到的是已验证过的历史状态），返回 `{applied, verify, rolled_back}`（09 §4 签名）。

### 7. 漂移检测与处置（core/drift.py）

`detect_drift`：读磁盘 recipe×2 / pipelines / distill/teacher.yaml，逐 key 与 `render_files(spec)` 比对，输出字段级清单（Spec JSON Pointer + recipe 键 + 双方值）。`resolve_code_wins`：解析手改值回写 project.yaml（mapped 直拷键 + recipe_method 逆变换 + pipeline steps + teacher 五字段）→ 按 Spec 再生成覆盖 → 手改内容无损迁移进 Spec；无法迁移的键（如 teacher.timeout_s，Spec 无对应字段）如实列 unmigrated 不猜。`resolve_spec_wins`：按 Spec 再生成；涉及手改文件必须 `confirmed=True` 否则退 6（丢弃手改属破坏性，R4 精神），丢弃清单进审计。

### 8. 附带裁决（00-overview §8）

- **#15 双 recipe 不收敛**：`train/recipe.yaml` 与 `recipes/llamafactory_sft.yaml` 保持生成物契约现状（同一模板写两处，历史路径各有消费方）；收敛收益小于迁移成本，且 verify G4 已对两处做一致性检查。drift 检测对两处同源键**两处同报**（同 pointer 两条 entry，file 不同）。
- **#14 evaluation.metrics 维持 file_edit 路由**：模板未参数化 metrics，改指标仍是代码修改；模板参数化（metrics 进 Spec→模板占位符）归后续里程碑，届时 route_intent 表加一行即可。
- **#13（随本 ADR 落定注入点）**：规则模式不编造代码，LLM/外层 agent 经 `propose_code_change(new_contents=...)` 提交 diff，平台只校验（预检）与落盘（apply_edit）。

## 后果

- 存量工程无基线：classify 保守按 generated_modified 处理，下一批接线 `baseline_init` 后自愈；期间只影响分类展示，不阻断任何既有流程。
- `agent/edits/`、`agent/proposals/` 证据目录只增不删；审计与 verify 报告可回溯（AGENTS §6.7 #6）。
- `code.propose`（L2）与 `code.apply`（L3，kind=code）从 09 §4「后续里程碑」转正为已实现；files/drift/regenerate 的 API 路由与 ProjectCodePage 归下一批接线。
- verify 每次落盘都跑 G5（副本里真跑 build_data.py，≤120s）：这是「落盘必须过 verify」的成本，单人场景可接受；过慢再议跳过 G5 的轻量预检档。
