# 门禁四档：命令与判据

`AGENTS.md` §1.2 只留摘要；这里是可直接复制执行的完整命令与判据（每行都对应 AGENTS §1.2 的一档）。

## 本机每次提交前必过

| 档 | 命令 | 通过判据 | 何时跑 |
| --- | --- | --- | --- |
| 构建 + 静态检查 | `uv sync && uv run ruff check . && uv run mypy` | 退出码 0；ruff/mypy 0 error | 每次提交前 |
| 测试 | `uv run pytest` | 退出码 0；400 passed、1 skipped | 每次提交前 |
| 前端构建与类型检查 | `pnpm -C web install && pnpm -C web build` | 退出码 0；生成 `web/dist/index.html` | 改 `web/` 后 |
| 引用与依赖 | `uv lock --check` | 退出码 0 | 改依赖后 |

> 沙箱里 `~/.cache/uv` 不可写时，先 `export UV_CACHE_DIR=$PWD/.cache/uv UV_PYTHON_INSTALL_DIR=$PWD/.cache/uv-python`。

## 运行冒烟（按改动范围挑）

| 档 | 环境 | 命令 | 通过判据 | 何时跑 |
| --- | --- | --- | --- | --- |
| 运行冒烟 | 本机 | `T=$(mktemp -d) && cd "$T" && "$OLDPWD/.venv/bin/ftflow" init && "$OLDPWD/.venv/bin/ftflow" new demo && "$OLDPWD/.venv/bin/ftflow" validate demo && "$OLDPWD/.venv/bin/ftflow" show demo --plan && "$OLDPWD/.venv/bin/ftflow" verify demo --standalone` | 退出码 0；输出 `OK   demo`、步骤表与 `PASS demo（standalone）`（G5 会真跑一次数据构建） | 改 CLI/Spec/生成器后 |
| 运行冒烟（容器） | 本机 podman VM | `T=$(mktemp -d) && cd "$T" && "$OLDPWD/.venv/bin/ftflow" init && printf '{"instruction":"你好","output":"您好"}\n' > raw.jsonl && "$OLDPWD/.venv/bin/ftflow" new demo --data raw.jsonl && "$OLDPWD/.venv/bin/ftflow" image build demo && "$OLDPWD/.venv/bin/ftflow" run demo --container` | 退出码 0；`image build` 输出 `digest：sha256:…` 且 `project.yaml` 的 `runtime.image_digest` 有值；status 显示 `data.build.container succeeded`；输出含「容器内只有 CPU」提示 | 改容器/镜像/执行器后 |
| 运行冒烟（训练进度指标） | 本机（需训练环境，见 `docs/guide/local-training-smoke.md`） | 用 `ftflow train <name>` 跑一次（假引擎也行，只要往 stdout 打一行 `{'loss': '1.2', 'learning_rate': '4e-05', 'epoch': '0.6'}`），再 `ftflow status` 与 `ftflow --json status` | 退出码 0；任务表有 `STEP`/`LOSS` 两列且数值与日志里那行一致；`--json` 的任务行含 `metrics`（`steps`/`loss`/`learning_rate`/`epoch`/`elapsed_s`/`eta_s`）；API 的 `/api/projects/<name>/jobs` 里同一个任务也有 `metrics` | 改指标解析、status 输出或 API 载荷后 |
| 运行冒烟（拉模型） | 本机（PATH 上要有 modelscope） | `T=$(mktemp -d) && cd "$T" && "$OLDPWD/.venv/bin/ftflow" init && "$OLDPWD/.venv/bin/ftflow" new demo && "$OLDPWD/.venv/bin/ftflow" pull demo --model`；再跑一次同样的命令 | 退出码 0；`cache/models/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master/` 里有权重文件；第二次输出含「缓存里已有」且明显更快（不重下）；没装 modelscope 命令时退 4 | 改模型拉取、缓存布局或解析逻辑后 |
| 运行冒烟（训练预检与模型解析） | 本机（需训练环境，见 `docs/guide/local-training-smoke.md`） | `T=$(mktemp -d) && cd "$T" && "$OLDPWD/.venv/bin/ftflow" init && "$OLDPWD/.venv/bin/ftflow" new demo && "$OLDPWD/.venv/bin/ftflow" train demo`；再 `ftflow train demo --method lora` | 第一次退出码 10，输出含 `qlora 需要 bitsandbytes` 与 `--method lora` 提示，且没有新建 `experiments/exp-*`；第二次退出码 0（依赖本机训练环境），`experiments/exp-*/recipe.yaml` 的 `model_name_or_path` 是本地快照绝对路径（`.../snapshots/master`）且没有 `quantization_bit`，`cmd.json` 的 `model` 段含 `id`/`source`/`path`/`local` | 改模型解析、方法预检或训练配方后 |
| 运行冒烟（训练） | 本机 MPS | 在 workspace 内 `FTFLOW_LLAMAFACTORY="$REPO/.cache/train-venv/bin/llamafactory-cli" "$REPO/.venv/bin/ftflow" train demo`（`REPO` 为仓库根绝对路径；工程先按 `docs/guide/local-training-smoke.md` 配好本地模型与 10 步） | 退出码 0；日志含 `train_loss`，`artifacts/adapters/exp-001/` 下有 adapter 权重 | 改 adapter/配方/生成器后；`sweep` 重跑应输出「跳过（已完成）」 |
| 运行冒烟（服务） | 本机 MPS | `FTFLOW_PYTHON="$REPO/.cache/train-venv/bin/python" "$REPO/.venv/bin/ftflow" serve demo --port 8123 --detach`，`curl -fsS http://127.0.0.1:8123/health` 后 POST `/v1/chat/completions`；或 `"$REPO/.venv/bin/ftflow" web --port 8010 &` 后 curl `/`、`/api/health`（web 是常驻服务，后台起、探活后 kill） | `/health` 200 且含 `adapter`/`device`；chat 返回 `choices[0].message.content` 与 `usage`；`/` 200 返回 index，`/api/health` 200 | 改 serve/web 命令后 |
| 运行冒烟（评测） | 本机 MPS | 在 workspace 内 `FTFLOW_PYTHON="$REPO/.cache/train-venv/bin/python" "$REPO/.venv/bin/ftflow" eval demo && "$REPO/.venv/bin/ftflow" audit demo && "$REPO/.venv/bin/ftflow" report demo` | 退出码 0；`audit` 重叠 0（缺分片时 audit 退 11 属阻断，先 `ftflow run demo` 建数据）；`evaluation.json` 有 `base`/`finetuned`；`report.md` ≤60 行 | 改 `eval.py` / 评测与审计命令后 |
| 运行冒烟（蒸馏·离线） | 本机（无需 key，用 fixture） | 把 `distill/teacher.yaml` 的 `provider` 改成 `ollama`（本地教师，无 key 也能估），再跑 `ftflow distill plan demo`；`ftflow distill run demo --limit 3 --fixture <录制的 JSONL>`；`ftflow distill status demo`；`ftflow distill build demo --version v001` | plan 退出码 0 且列出单价来源与假设（未改 provider 且无 key 时退 2，属凭据缺失）；run 退出码 0，`distill/traces/v001.jsonl` 每条含 `reasoning_content`/`tokens_in`/`tokens_out`/`cost`/`params_hash`/`prompt_version`/`trace_source`；重跑 `cached=2`（模板带 2 条种子）且 0 次教师调用；build 产出 `datasets/processed/v001/dataset.jsonl`（assistant 带 `reasoning_content`）与 `dataset.yaml` | 改蒸馏引擎、教师配置或打包逻辑后 |
| 运行冒烟（实时跟随） | 本机 | `ftflow run demo --detach`，再 `ftflow logs <job-id> -f`（`<job-id>` 取自 `ftflow --json status`）与 `ftflow status --watch`；两者都用 Ctrl-C 结束 | 退出码 0；跟随期间能看到新行，任务终态后 `logs -f` 自己结束；`ftflow --json logs <job-id> -f` 与 `ftflow --json status --watch` 退 2 | 改日志跟随或状态监视后 |
| 运行冒烟（工程列表与概览） | 本机 | `ftflow init && ftflow new demo && ftflow project list`；再改工程里一个文件后重跑 `ftflow project list`；最后 `ftflow project show demo` | 退出码 0；表头含 `STAGE`/`LAST RUN`/`DISK`/`GIT`/`LAST COMMIT`；工程行的 `GIT` 先 `clean`、改文件后变 `dirty`；`--json` 的 `data[0]` 含 `stage`/`disk_bytes`/`git`/`last_commit`；`project show` 输出含 `Spec：`/`数据版本`/`最近 N 个 run`/`锁文件`/`可用磁盘`，`--json` 的 `data` 含 `spec`/`data`/`runs`/`lock`/`disk` | 改工程列表、概览、阶段判定或 git 状态后 |
| 运行冒烟（数据 Agent·提案） | 本机（无 key，规则模式） | `T=$(mktemp -d) && cd "$T" && "$OLDPWD/.venv/bin/ftflow" init && printf '{"messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"您好"}]}\n' > raw.jsonl && "$OLDPWD/.venv/bin/ftflow" new demo --data raw.jsonl && "$OLDPWD/.venv/bin/ftflow" data profile demo && "$OLDPWD/.venv/bin/ftflow" agent data demo --dry-run && "$OLDPWD/.venv/bin/ftflow" agent data demo --plan` | 退出码 0；`reports/profile.json` 与 `reports/generation.md` 存在；`agent/proposals/demo/schema-v1.yaml` 含 `mode: rule` 与 `evidence`；`agent/proposals/demo/cleaning-v1.diff` 以 `--- pipelines/data_pipeline.yaml` 开头（无差异时是一行说明，不是补丁）；`datasets/` 内容未被改动；缺画像时退 2 | 改画像、提案或 Agent 边界后 |
| 运行冒烟（数据 Agent·执行） | 本机 | 在上一档的 workspace 里跑 `ftflow agent apply demo cleaning-v1.yaml --yes` | 退出码 0；`project.yaml` 的 `data.pipeline` 与提案 `steps` 一致，`pipelines/data_pipeline.yaml` 与它一致；`datasets/validated/train.jsonl` 产出；`agent/audit/demo.jsonl` 有一行，含 `proposal_id`/`approved_at`/`command` 与产物 `sha256`；`agent/snapshots/demo/<id>/project.yaml` 在位；不加 `--yes` 且非交互时退 2 且不写审计 | 改 apply、审批或审计边界后 |
| 运行冒烟（数据 Agent·收集） | 本机 | 在 workspace 里写 `projects/demo/datasets/source/collect.yaml`（`sources:` 每项含 `id`/`type` 与 `path`/`url`/`dataset_id`，可带 `license`/`paid`），再跑 `ftflow agent data demo --collect`；把某项改成 `paid: true` 重跑一次 | 退出码 0；`datasets/source/<id>/` 里有文件；`datasets/source/sources.lock` 与 `datasets/source/manifest.yaml` 有该来源且带 `license`；`reports/collect.json` 的 `duplicates.duplicate_rate` ≥ 0 且 `deleted` 为 false；付费来源无 `--approve` 退 6 且不落目录，加 `--approve` 退 0；来源不可达退 4 | 改收集、审批门或来源登记后 |
| 运行冒烟（归档与恢复） | 本机 | `ftflow init && ftflow new demo`；改工程里一个文件后 `ftflow project archive demo --yes`；再改一次并 `ftflow project restore demo archive/<今天> --yes`；最后 `ftflow project unarchive demo` | 退出码 0；`registry/projects.yaml` 有一条 `status: archived` 与 `tag: archive/<日期>`，工程里有同名 tag；restore 后文件回到归档那一版且 `git status` 显示未提交改动（可 `ftflow save` 提交或 `git checkout .` 撤销）；unarchive 后登记表 `status: active` 且 tag 仍在；无改动时非交互环境跑 archive 退 2 | 改归档、登记表或恢复逻辑后 |
| 运行冒烟（pre-commit 拒大文件） | 本机 | `ftflow init && ftflow new demo`；进 `projects/demo` 后 `dd if=/dev/zero of=big.bin bs=1024 count=1200`，`git add -f big.bin && git commit -m t`；再 `git reset` 后 `echo hi > notes.md && git add -f notes.md && git commit -m ok` | 第一次提交被拒（退出码非 0），输出含 `pre-commit 拒绝` 与 `artifacts/`，`git log` 里没有 big.bin；第二次退出码 0 且提交里有 notes.md（不 reset 的话 big.bin 还在暂存区，仍会被拒）；`.git/hooks/pre-commit` 存在且可执行 | 改工程 git 钩子或大文件阈值后 |
| 运行冒烟（自愈） | 本机（假引擎报 OOM，无需 GPU） | 用假引擎当 `FTFLOW_LLAMAFACTORY`（打印 `torch.OutOfMemoryError: CUDA out of memory` 后退 1），工程 Spec 里设 `runtime.restart.max=1`、`backoff_s=[0]`、`batch_size=8`、`grad_accum=4`，跑 `ftflow train demo --detach`；再把 `batch_size` 改成 1、`grad_accum` 改成 1024 重跑一次 | 第一次：任务重启过一次，`experiments/exp-<NNN>/recovery.json` 有 `action: heal` 的记录（`batch_size` 8→4、`grad_accum` 4→8，带证据行），`project.yaml` 与 `recipes/llamafactory_sft.yaml` 跟着改（`git diff` 可见）；第二次（白名单用尽）：任务终态 failed 且退出码 6，`recovery.json` 有 `action: requires_approval`，`diagnosis.md` 有「需要人工审批」 | 改自愈、白名单或恢复逻辑后 |
| 运行冒烟（daemon） | 本机 | `ftflow daemon start` → `ftflow daemon status` → `ftflow daemon stop`；再用 `kill -9 <PID>` 误杀 supervisor 后 `ftflow daemon start` 重接管 | 退出码 0；status 给出 `supervisor 运行中（PID …）` 与 `托管任务：N`；误杀后 status 报「supervisor 已退出（状态文件是残留）」，重新 start 后在跑任务仍是同一个 job id（没重启）；`daemon stop` 后在跑任务仍 running；没有 supervisor 时 `daemon stop` 退 2；容器任务的行里有容器 ID | 改 supervisor、daemon 或托管状态后 |
| 运行冒烟（Web 写操作） | 本机 | `ftflow web --port 8799 &`（常驻服务，后台起、探活后 kill），再 `curl -fsS http://127.0.0.1:8799/api/projects/demo`、`curl -sN --max-time 5 http://127.0.0.1:8799/api/projects/demo/jobs/<job-id>/logs`、`curl -s -X POST -H 'Idempotency-Key: k1' -H 'content-type: application/json' -d '{"kind":"data.build"}' http://127.0.0.1:8799/api/projects/demo/runs`（同键再放一次） | `actions` 含 `ftflow run demo`；SSE 返回 `text/event-stream` 且含 `"type": "done"`；POST 无幂等键 400、带键 202、同键再放 200 且 job id 相同 | 改 API/前端/SSE 后 |
| 运行冒烟（训练） | 训练机 | 无（尚无镜像） | 无对象，本档未验证 | 首个训练镜像落地后转真 |

## 门禁通则

- 命令列只放能直接复制执行的命令；判据一律「退出码 + 关键字」，缺退出码的判据不算。
- 无对象写「无（原因）」，不写「通过」；0 对象等于本档未验证。
- 常驻服务不跑前台，改成探活（`curl -fsS` 或 `--help`）。
- 可能挂起的命令外层加超时；本机无 `timeout`，替代方案见 AGENTS §1.3。
- 没在本表声明环境真跑过的命令不进这里，只进 AGENTS §1.3。
- 四档按环境分别收口：0 = 该环境全过；1 = 有失败；2 = 有未验证档。交付说明写清哪个环境的哪档未验证。
