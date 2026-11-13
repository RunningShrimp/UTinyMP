# T-M1-19 MPS 冒烟端到端记录

- 日期：2026-11-13；执行人：AI agent（单机自测）；基线：`main` @ 1a61478 + 本记录所列两处 bug 修复
- 环境：macOS arm64（Apple M4 / 24 GB / MPS）；模型 `Qwen/Qwen2.5-0.5B-Instruct` 本地快照
  `repo/.cache/modelscope/models/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master`（model.safetensors 988 MB 在位）；
  训练引擎 `repo/.cache/train-venv/bin/llamafactory-cli`（LLaMA-Factory 0.9.5 + torch 2.15.0）
- workspace：`/tmp/ftflow-m1-smoke.RDhf2F`（`mktemp -d` 临时目录，`ftflow init` 退出码 0，`state/chat.db` 随 init 建好）
- 样例数据：`/tmp/ftflow-m1-smoke-data.jsonl`，40 行 alpaca 格式（instruction/input/output，电商客服问答，真实成句）
- 驱动方式：全部 CLI 对话驱动（`ftflow chat send --new` / `ftflow chat --cid` REPL + `/state` + `/approve`）；GUI 留给用户自验
- 环境变量（每条命令前 export，detached worker 继承）：
  `UV_CACHE_DIR` `UV_PYTHON_INSTALL_DIR`（仓库 .cache）、`FTFLOW_LLAMAFACTORY`（train-venv 引擎）、
  `MODELSCOPE_CACHE`、`HF_HOME`、`WANDB_DISABLED=true`

## 结论

链路走通：**诉求 → briefing 卡 → 审批 → staging 链（生成/导入/画像/审计/构建 Job）→ deploy 卡 → 审批起训 → 宿主 MPS 真训 → train_report → done**。
跑了两轮：第一轮跑通主链并暴露 2 个控制面 bug（随修随测）；第二轮用修复后代码一次性走通全链。
验收判据 eval loss < 5.0：**满足**（平台评测 finetuned loss 3.0257；评测集仅 1 行，只证链路不证泛化）。

## 证据一：消息 seq 链路与 state 迁移

### 会话 1 `conv-20261113-041651-ff28`（第一轮，含预检拦截与恢复）

首条诉求（一次给全五项）：

> 用 /tmp/ftflow-m1-smoke-data.jsonl 的 40 条客服问答数据在本机微调 Qwen2.5-0.5B，验收 eval loss < 5.0，本机 MPS、10 分钟内，不做多语言

| seq | role/type | 内容要点 |
| --- | --- | --- |
| 1 | user/text | 首条诉求（`chat send --new`，seq=1，state 直接 briefing） |
| 2–3 | tool_call/tool_result `task.analyze` | 缺口 0 项（五槽位齐） |
| 4 | approval kind=brief pending | `apr-b0c7e798` 简报卡 |
| 5 | assistant/text | 简报五要素（背景/目标/非目标/验收/约束） |
| 6–15 | staging 链五对工具 | code.generate（新增 16 文件）→ data.import（40 行拒 0）→ data.profile（40 行 3 字段）→ audit.run（无重叠）→ job.start（`job-20261113-041704-1beb`，detached） |
| 16 | assistant/text | staging 完成摘要 |
| 17 | system/stage | 构建 Job succeeded（`/state` 读取路径兜底回填） |
| 18 | approval kind=deploy pending | `apr-cf84f4cb` 起训卡（core 策略自动出卡） |
| 19 | assistant/text | 构建成功、起训卡就绪 |
| 20–21 | train.deploy 工具对 | **ok=false：预检 METHOD 未过**（qlora 缺 bitsandbytes，码 10） |
| 22 | system/error | 码 10 + hint（retryable），会话停留 staging、卡片仍 approved |
| 23 | user/text | 按 Spec 修配方（见下）后发任意消息重触发 |
| 24–25 | train.deploy 工具对 | ok=true，起训 `job-20261113-041906-c452`（target=local） |
| 26 | assistant/text | 已起训 |
| 27 | system/stage | 训练 Job succeeded（兜底回填） |
| 28 | assistant/train_report | status=succeeded（全文见证据三） |

state 迁移序列（chat_events）：
`none→drafting→briefing→approved→staging→running→done`
（各级原因：创建会话 / planner 推进 provide_info / 简报审批通过 §8#5 / 进入工程生成 §8#6 / 部署审批起训 §8#8 / Job succeeded 报告回话 §8#9）

### 会话 2 `conv-20261113-043826-8ea5`（第二轮，修复后一次过）

同一诉求文本。seq 链路：1 user → 2-3 task.analyze → 4 简报卡 `apr-54f9d156` → 5 简报正文 → 6-15 staging 链（工程 `tmp-ftflow-m1-smoke-data-jsonl-2`，构建 Job `job-20261113-043838-7bad`）→ 16 staging 摘要 → 17 stage 事件 → 18 deploy 卡 `apr-e9afb4b0` → 19 构建成功 → 20-21 train.deploy ok=true（起训 `job-20261113-043917-7dc9`）→ 22 已起训 → 23 stage 事件 → 24 train_report succeeded。
本轮 deploy 审批前先把 Spec 修到 lora + Instruct 模型 id（同会话 1 的口径），预检一次过，无 error 消息。

state 迁移序列：`none→drafting→briefing→approved→staging→running→done`（同上各级原因）。

## 证据二：project.yaml 片段（会话 2 生成，含 /task/brief）

`projects/tmp-ftflow-m1-smoke-data-jsonl-2/project.yaml`（修复 bug2 后生成）：

```yaml
metadata:
  name: tmp-ftflow-m1-smoke-data-jsonl-2
  version: 0.1.0
  generated_by: ftflow-0.1.0
  goal: 用 /tmp/ftflow-m1-smoke-data.jsonl 微调 Qwen2.5-0.5B，验收：loss < 5.0
task:
  brief:
    background: 用 /tmp/ftflow-m1-smoke-data.jsonl 的 40 条客服问答数据在本机微调 Qwen2.5-0.5B，验收
      eval loss < 5.0，本机 MPS、10 分钟内，不做多语言
    goal: 用 /tmp/ftflow-m1-smoke-data.jsonl 微调 Qwen2.5-0.5B，验收：loss < 5.0
    non_goals:
    - 多语言
    acceptance:
    - criterion: eval loss < 5.0
      how_to_verify: 评测 loss 末值 < 5.0（experiments/exp-NNN/summary.json）
model:
  id: Qwen/Qwen2.5-0.5B-Instruct   # 会话 1/2 起训前按冒烟先例改（原文抽出的 Qwen2.5-0.5B 解析不到本地快照）
  source: modelscope
training:
  steps:
  - task: sft
    method: lora                    # 起训前改：qlora 在 macOS 无 bitsandbytes（预检拦截见会话 1）
    backend: llamafactory
```

说明：`model.id` 与 `method` 的两处修改是**对生成工程 Spec 的修改**（照 `docs/guide/local-training-smoke.md` §2 口径：改 project.yaml → 删配方 → `ftflow regenerate`，退出码 0），不是改代码默认值；抽取出的 `Qwen2.5-0.5B` 与 `qlora` 都是槽位/Spec 的既有行为。

## 证据三：训练数字与 train_report

- summary.json：`projects/tmp-ftflow-m1-smoke-data-jsonl-2/experiments/exp-002/summary.json`
  （`status=succeeded`、`exit_code=0`、`duration_s=19.3`、`adapter_dir=artifacts/adapters/exp-002`）
- final loss 2.353 / steps 5 / epoch 1.0（来源：训练日志解析，`ftflow status` metrics 与 train_report 同源）
- train_runtime 10.74 s、train_loss 2.5713（来源：`artifacts/adapters/exp-002/train_results.json`）
- 命令凭证：`experiments/exp-002/cmd.json` 记 `model.path=…/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master, local=true`；
  配方副本 `experiments/exp-002/recipe.yaml` 的 `model_name_or_path` 已是本地快照路径，`finetuning_type: lora`、`cutoff_len: 1024`、`num_train_epochs: 1`
- train_report 消息（seq 24）：

```json
{"status": "succeeded", "elapsed_s": 19.3, "epochs": 1, "final_loss": 2.353,
 "eval_loss": null, "vram_peak_mib": null, "tokens_per_s": null, "findings": [],
 "evidence": ["projects/tmp-ftflow-m1-smoke-data-jsonl-2/experiments/exp-002/summary.json",
              "state/logs/job-20261113-043917-7dc9.log"],
 "buttons": ["查看日志", "查看状态"]}
```

- 会话 1 同构：`projects/tmp-ftflow-m1-smoke-data-jsonl/experiments/exp-002/summary.json`（duration_s=25.098），train_report（seq 28）status=succeeded / final_loss=2.353 / elapsed_s=25.1

### 验收对照：eval loss < 5.0

- 训练本身没出 eval_loss（配方无 `do_eval`，只有 `eval_dataset: valid`），train_report 的 `eval_loss` 为 null——如实记录，不编数。
- 用平台评测补验（冒烟先例 §4 口径）：`ftflow eval <name>` 退出码 0，报告 `reports/evaluation.json`：
  base loss 3.4672 / PPL 32.05 / char_f1 0.271；**finetuned loss 3.0257 < 5.0，判据满足**；delta loss −0.4415。
- 限制：split 后评测集 1 行，只证链路通，不证明泛化；达标线按 §5.3 #6 等训练机复核。

## 各命令退出码与耗时

| 命令 | 退出码 |
| --- | --- |
| `ftflow init` | 0 |
| `ftflow chat send --new "<诉求>" --json`（两轮） | 0 |
| REPL `/state`、`/approve`（会话 1 ×3、会话 2 ×3） | 0 |
| `ftflow status`（轮询多次） | 0 |
| `ftflow regenerate <name>`（两轮） | 0 |
| `ftflow eval <name>`（修复后默认 adapter 解析） | 0 |
| `ftflow eval <name> --adapter artifacts/adapters/exp-002`（修复前显式路径） | 0 |
| `ftflow eval <name>`（修复前，bug1 现场） | 9（评测 Job ENGINE_ERROR，见 bug 清单） |
| 会话 1 deploy 预检 | 码 10（错误落消息，REPL 本身退出 0，会话按设计停留 staging） |

耗时（墙钟，含人工轮询/审批与中途改 Spec）：
- 会话 1 首条诉求 → done：167 s（其中真训 train_runtime 14.3 s，Job 全程 25.1 s；构建 0.04 s）
- 会话 2 首条诉求 → done：105 s（train_runtime 10.7 s，Job 全程 19.3 s）
- 全程远低于「10 分钟内」约束与 15 分钟轮询上限；轮询间隔 ≥15 s。

## 修复的 bug 清单（随修随测）

1. **eval 默认 adapter 解析不到（控制面，会话 1 起训后实测命中）**
   - 位置：`src/ftflow/core/runner.py`（describe_eval）
   - 问题：每次训练把 adapter 写进 `artifacts/adapters/exp-NNN`（§6.7 #3），而 `describe_eval` 不传 adapter 时落回 eval.py 默认 `artifacts/adapters`（父目录恒存在）→ `PeftModel.from_pretrained` 报「找不到 adapter_config.json」，评测 Job 退 9。评测默认路径自 per-exp 布局引入后即为死路径。
   - 修复：新增 `runner.newest_adapter(project_dir)`（编号最大的含 `adapter_config.json` 的 exp-NNN），`describe_eval` 在未显式给 adapter 时自动解析；显式 `--adapter` 优先，无 exp 目录保持原行为（不猜）。
   - 验证：`tests/test_eval.py` 新增 3 例（解析最新/无 adapter 跳过/显式优先）全绿；真机 `ftflow eval <name>`（不带 --adapter）退出码 0，自动解析到 exp-002。
2. **对话流生成的 project.yaml 丢 /task/brief（控制面，T-M1-19 验收三件之一缺失）**
   - 位置：`src/ftflow/agent/tools.py`（_code_generate）、`src/ftflow/core/workspace.py`（new_project/_build_project）
   - 问题：`_code_generate` 只把 goal/model id 传给 `new_project`，简报（编译校验过的那份）没写进工程 Spec → project.yaml 无 `/task/brief`。
   - 修复：`new_project` 增加可选 `brief` 参数，`_build_project` 把简报按字段序写进 `task.brief`（校验仍走 `load_project`，非法映射在生成时报错）；`_code_generate` 从 spec 草稿取 `task.brief` 传入。无简报路径（`ftflow new`）行为不变。
   - 验证：`tests/test_agent_tools_chat.py` 新增 2 例（带简报写入/无简报不写空段）；会话 2 端到端复验，生成的 project.yaml 含完整 `/task/brief`（见证据二）。

修复后门禁（全部退出码 0）：`uv run pytest tests/ -p no:cacheprovider`（**708 passed, 1 skipped**）、`uv run ruff check .`（All checks passed）、`uv run mypy`（no issues in 50 source files）、`bash scripts/fitness_check.sh`（core 无反向依赖、无引擎字面量）。

## 发现（未修，建议后续处理）

1. **serve 生成物同款 adapter 路径问题**：`templates/project/serve/app.py.tpl` 写死 `ADAPTER = artifacts/adapters`（L33，L144-145 直接加载）。per-exp 布局下 `ftflow serve` 默认加载 adapter 会在同一点失败（父目录恒存在）。本次冒烟未跑 serve，未改动；修法与 eval 同思路，但模板受 G1（不 import ftflow）约束，需在模板内实现解析。
2. **简报 how_to_verify 与实际证据位置不符**：planner 合成的验收判据写「评测 loss 末值 < 5.0（experiments/exp-NNN/summary.json）」，但 summary.json 只有 Job 级字段（duration_s/exit_code 等），loss 在日志/train_report/evaluation.json。建议后续把合成文案对准真实证据位置（agent/planner.py 验收合成处）。
3. **docs/guide/local-training-smoke.md §3/§4 的命令与现行布局有出入**：指南记录的 adapter 落点（`artifacts/adapters/` 扁平）与 `ftflow eval cs` 默认可用，是 per-exp 布局引入前的实测；本任务不改其他文档，仅记录。

## 未验证项

- GUI（`ftflow web` + React）全链路：本任务按范围只走 CLI；GUI 留用户自验。
- T-M1-20 的 SSE 断线补发：不在本任务范围。
- 显存采样：macOS 无 nvidia-smi，`vram_peak_mib` 为 null（冒烟先例 §7 属预期）；真值待训练机。
- 收敛与泛化：1 epoch × 40 行，仅验链路；eval loss 达标是 1 行测试集上的数字，不作效果结论。
- serve / export / distill / 远端派发链路：不在 T-M1-19 范围。
- workspace 是 mktemp 临时目录，重启即清；本记录引用的路径为当时实测值。
