# AGENTS.md — model_train_framework

> 本文件是本仓库的最高行为准则，面向参与开发的人与 AI 助手。
> 只保留「每次动手都可能用到」的规则；产品设想、架构长文与领域资料放 `docs/`。
> 规则写成四元组：**当 X → 做 Y｜判据 Z｜检查 C**。删掉形容词后仍要能判对错。

| 项 | 取值 |
| --- | --- |
| 负责人 | rs（单人 + AI 审查） |
| 基线日期 | 2026-11-04 |
| 适用范围 | 本仓库全部代码、测试、文档、配置与生成器模板（`templates/`）；首期为 Python 控制面 + CLI + `ftflow web` 界面 + SSH 远端 agent |
| 项目定位 | Agent-native 的微调工程生成与执行平台：输入目标与数据，生成可独立运行的训练工程（数据管线、薄封装脚本、recipe、评测、推理服务），负责调度执行、后台托管、SSH 远端执行、教师蒸馏与对比；Agent 负责规划与诊断，确定性 Runtime 执行 |
| 本文件预算 | ≤400 行 / <32 KiB |

## 0 怎么用与冲突裁决

### 0.1 优先级
冲突时自上而下：**安全** > **可运行** > **在跑的训练/评测任务不受扰** > **用户当次指令** > **本文件** > **docs/ 与计划文档** > **个人风格**。

上级规则覆盖下级时，在当次交付说明写明「覆盖了哪条、为什么」。

### 0.2 冲突裁决
| # | 当 | 做 | 判据 |
| --- | --- | --- | --- |
| 1 | 文档间规则冲突 | 按 0.1 裁决，两处都改或改一处并留一行指针 | 改完能在同一处读全，不留两套口径 |
| 2 | 本文件与用户当次指令冲突 | 先执行用户指令并留痕，再问是否改本文件 | 用户点头后同一提交更新本文件 |
| 3 | 两条规则互斥，或一条不可判定（没阈值/没动作） | 标覆盖关系并删掉被覆盖的一条；不可判定的改写成四元组或删掉 | 搜同一关键词只命中一处；拔掉形容词仍能判对错 |
| 4 | 本文件与实测事实冲突 | 以实测为准，改本文件并记基线日期 | 命令能复现表内输出 |

模糊词扫描（自查用，命中行必须改写）：

```bash
grep -nE '尽量|适当|合理|优雅|强大|完美|高质量|简洁|完善|丰富' AGENTS.md
```

上面这行本身会被自检脚本排除，别删。

### 0.3 事实分级与作废留痕
**实测 > 官方文档 > 推断**。写进本文件的事实，能在本机复现的才算实测；只从文档来的标「官方文档」；推断只进 §1.3。

作废的事实不删除，改成 `~~旧值~~ → 新值（YYYY-MM-DD，原因）`，保留一行。新事实写的当天更新「基线日期」。

## 1 工程事实与门禁

### 1.1 事实表
| 项 | 取值 | 复核方式 |
| --- | --- | --- |
| 项目名 | model_train_framework | 本目录 |
| 技术栈 | 已落地：Python 3.12（uv）· Pydantic v2 · PyYAML · FastAPI 0.162 + uvicorn 0.54（web API 与界面）· pytest/ruff/mypy；v0.1 计划：SQLite（Repository 隔离）· MLflow file store · 本地文件；前端 React 19.3 + TS 5.9 + Vite 8.3（`web/`）；训练引擎 LLaMA-Factory（Unsloth 顺延 M8）；容器 Podman 6.1.4（podman machine，linux/arm64 / overlay）；远程 OpenSSH；教师 OpenAI 兼容 | `uv run python -V`、`node -v`；逐项复核 |
| 语言 | Python（控制面 `src/ftflow/`）；TypeScript（GUI `web/`） | `ls src/ftflow` |
| 构建 | `uv sync`（32 包，退出码 0）；`uv build` 未验证 | 重跑看退出码 |
| 测试 | `uv run pytest`：252 passed、1 skipped（容器集成需 `FTFLOW_CONTAINER=1`），退出码 0 | 重跑看 passed/skipped 与退出码 |
| 静态检查 | `uv run ruff check .`、`uv run mypy`：0 error，退出码 0；`pnpm -C web build` 含 `tsc --noEmit` | 重跑看退出码 |
| 运行 | `uv run ftflow --version` / `init [--force]` / `new [--goal] [--model] [--data]` / `list` / `validate` / `show --plan` / `verify --standalone` / `regenerate` / `run [--detach] [--container]` / `train [--detach]` / `eval [--detach] [--adapter]` / `audit` / `report` / `serve [--port] [--detach]` / `sweep` / `import <name> --source|--from` / `export <name> --to` / `distill plan\|run\|status\|report\|build` / `web [--port]` / `status` / `logs` / `retry <job-id>` / `stop <job-id>` / `save` / `archive` / `image build`：退出码 0（契约破坏时 `verify` 为 12；预算超限 14；教师失败 15；质量门未过 5；需审批 6） | 重跑看退出码 |
| 引用与依赖 | `uv lock --check`：退出码 0（32 包）；import 图检查未选工具 | 重跑看退出码 |
| 版本串 | 0.1.0（pyproject；未打 tag） | `uv run ftflow --version`；`git tag` |
| 本机环境 | macOS arm64，Apple M4 / 24 GB / 10 核 / 799 GB；python 3.15.1 / node 26.12.0 / uv 0.13.1 / git 2.54.0 | `sysctl -n hw.memsize hw.ncpu`；`python3 --version` 等逐条跑 |
| 运行镜像 | `ftflow-runtime:0.1`（python:3.12-slim + pyyaml）；容器内构建跑通 | `ftflow image build` 退出码 0；`podman image exists ftflow-runtime:0.1` |
| 训练环境 | 正式训练 Linux + NVIDIA 单机；本机已装 LLaMA-Factory 0.9.5 + torch 2.15.0（MPS），Qwen2.5-0.5B 在 `.cache/modelscope`；只跑 ≤1B 验链路 | `ftflow train` 10 步冒烟退出码 0（步骤见 `docs/guide/local-training-smoke.md`）；显存/吞吐结论见训练机 |
| uv 缓存与解释器 | 沙箱内 `~/.cache/uv`、`~/.local/share/uv` 不可写；设 `UV_CACHE_DIR=<repo>/.cache/uv`、`UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` 后正常 | `UV_CACHE_DIR=.cache/uv UV_PYTHON_INSTALL_DIR=$PWD/.cache/uv-python uv python list` 退出 0 |
| 分层 | 见 §3.1；当前 `docs/{spec,design,adr,guide}`、`src/`、`web/`、`tests/`、`templates/`、`examples/` | `find . -maxdepth 2 -type d` |

Python 3.15 是本机开发解释器；训练运行时版本以训练镜像为准，落地前不进事实表（见 §1.3）。

### 1.2 门禁四档
空仓库基线：四档在各环境均为「无对象，本档未验证」，不得记通过。首个可运行单元落地后逐档转真，把实际命令与退出码写回本节。

| 档 | 环境 | 命令 | 通过判据 | 何时跑 |
| --- | --- | --- | --- | --- |
| 构建 + 静态检查 | 本机 | `uv sync && uv run ruff check . && uv run mypy` | 退出码 0；ruff/mypy 0 error | 每次提交前 |
| 测试 | 本机 | `uv run pytest` | 退出码 0；253 passed、1 skipped | 每次提交前 |
| 前端构建与类型检查 | 本机 | `pnpm -C web install && pnpm -C web build` | 退出码 0；生成 `web/dist/index.html` | 改 `web/` 后 |
| 运行冒烟 | 本机 | `T=$(mktemp -d) && cd "$T" && "$OLDPWD/.venv/bin/ftflow" init && "$OLDPWD/.venv/bin/ftflow" new demo && "$OLDPWD/.venv/bin/ftflow" validate demo && "$OLDPWD/.venv/bin/ftflow" show demo --plan && "$OLDPWD/.venv/bin/ftflow" verify demo --standalone` | 退出码 0；输出 `OK   demo`、步骤表与 `PASS demo（standalone）`（G5 会真跑一次数据构建） | 改 CLI/Spec/生成器后 |
| 运行冒烟（容器） | 本机 podman VM | `T=$(mktemp -d) && cd "$T" && "$OLDPWD/.venv/bin/ftflow" init && "$OLDPWD/.venv/bin/ftflow" new demo && "$OLDPWD/.venv/bin/ftflow" image build && "$OLDPWD/.venv/bin/ftflow" run demo --container` | 退出码 0；status 显示 `data.build.container succeeded` | 改容器/镜像/执行器后 |
| 运行冒烟（训练） | 本机 MPS | 在 workspace 内 `FTFLOW_LLAMAFACTORY="$REPO/.cache/train-venv/bin/llamafactory-cli" "$REPO/.venv/bin/ftflow" train demo`（`REPO` 为仓库根绝对路径；工程先按 `docs/guide/local-training-smoke.md` 配好本地模型与 10 步） | 退出码 0；日志含 `train_loss`，`artifacts/adapters/exp-001/` 下有 adapter 权重 | 改 adapter/配方/生成器后；`sweep` 重跑应输出「跳过（已完成）」 |
| 运行冒烟（服务） | 本机 MPS | `FTFLOW_PYTHON="$REPO/.cache/train-venv/bin/python" "$REPO/.venv/bin/ftflow" serve demo --port 8123 --detach`，`curl -fsS http://127.0.0.1:8123/health` 后 POST `/v1/chat/completions`；或 `"$REPO/.venv/bin/ftflow" web --port 8010 &` 后 curl `/`、`/api/health`（web 是常驻服务，后台起、探活后 kill） | `/health` 200 且含 `adapter`/`device`；chat 返回 `choices[0].message.content` 与 `usage`；`/` 200 返回 index，`/api/health` 200 | 改 serve/web 命令后 |
| 运行冒烟（评测） | 本机 MPS | 在 workspace 内 `FTFLOW_PYTHON="$REPO/.cache/train-venv/bin/python" "$REPO/.venv/bin/ftflow" eval demo && "$REPO/.venv/bin/ftflow" audit demo && "$REPO/.venv/bin/ftflow" report demo` | 退出码 0；`audit` 重叠 0（缺分片时 audit 退 11 属阻断，先 `ftflow run demo` 建数据）；`evaluation.json` 有 `base`/`finetuned`；`report.md` ≤60 行 | 改 `eval.py` / 评测与审计命令后 |
| 运行冒烟（蒸馏·离线） | 本机（无需 key，用 fixture） | 把 `distill/teacher.yaml` 的 `provider` 改成 `ollama`（本地教师，无 key 也能估），再跑 `ftflow distill plan demo`；`ftflow distill run demo --limit 3 --fixture <录制的 JSONL>`；`ftflow distill status demo`；`ftflow distill build demo --version v001` | plan 退出码 0 且列出单价来源与假设（未改 provider 且无 key 时退 2，属凭据缺失）；run 退出码 0，`distill/traces/v001.jsonl` 每条含 `reasoning_content`/`tokens_in`/`tokens_out`/`cost`/`params_hash`/`prompt_version`/`trace_source`；重跑 `cached=2`（模板带 2 条种子）且 0 次教师调用；build 产出 `datasets/processed/v001/dataset.jsonl`（assistant 带 `reasoning_content`）与 `dataset.yaml` | 改蒸馏引擎、教师配置或打包逻辑后 |
| 运行冒烟（训练） | 训练机 | 无（尚无镜像） | 无对象，本档未验证 | 首个训练镜像落地后转真 |
| 引用与依赖 | 本机 | `uv lock --check` | 退出码 0 | 改依赖后 |

门禁通则：

- 命令列只放能直接复制执行的命令；判据一律「退出码 + 关键字」，缺退出码的判据不算。
- 无对象写「无（原因）」，不写「通过」；0 对象等于本档未验证。
- 常驻服务不跑前台，改成探活（`curl -fsS` 或 `--help`）。
- 可能挂起的命令外层加超时；本机无 `timeout`，替代方案见 §1.3。
- 没在表内声明环境真跑过的命令不进 §1.2，只进 §1.3。
- 四档按环境分别收口：0 = 该环境全过；1 = 有失败；2 = 有未验证档。交付说明写清哪个环境的哪档未验证。

### 1.3 待验证区
格式：`项 — 现状 — 复核方式 — 期限`。验证完搬进 §1.1 或 §1.2，并删掉本行。

| 项 | 现状 | 复核方式 | 期限 |
| --- | --- | --- | --- |
| 训练镜像（目标环境） | 两引擎未装，镜像 Python 版本未定 | 目标环境 `nvidia-smi` + `python -V` + 固定版本一次 SFT 冒烟 | 首轮真实训练前 |
| `timeout` 命令 | 本机无（macOS 未自带，`command -v timeout` 与 `command -v gtimeout` 均退出 1） | 装 coreutils 拿 `gtimeout`，或用 `python -c "import subprocess,sys; subprocess.run(sys.argv[1:], timeout=N)"` 包裹 | 首次写门禁命令时 |
| 架构 fitness check | 未选工具 | import-linter 或 grep 依赖方向 | 首次拆分包时 |
| 远端指纹确认与 agent 安装 | `remote probe` 只验连通性与环境；`install_plan` 只打印命令，不执行 | 目标机 `ssh` 往返 + 装 systemd --user agent + 版本握手 | M5 收尾前 |
| 教师 API 实测 | 蒸馏引擎用 fixture 与 MockTransport 验证；真实 token 计费、真实响应字段名未验 | 拿真 key 跑 `distill run --limit 3`，核对 tokens/cost 与 `reasoning_content` | M6 收尾前 |
| 容器内训练 | `runtime.mode: container` 时训练走 podman，但运行镜像内无引擎 | 训练镜像里装 LLaMA-Factory 后跑一次 10 步 | 首个训练镜像落地后 |

## 2 不可妥协底线

### 2.1 安全
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 要提交密钥/token/连接串/SSH 密码 | 放 `.env` 或 secret manager，`.env` 进 `.gitignore`；SSH 密码只进系统 keyring | 仓库与日志都搜不到真实凭据 | `git grep` 只命中占位；日志脱敏抽查 |
| 2 | 要删文件/目录/数据 | 先确认绝对路径与备份，再删 | 删除前有备份或可重建命令 | 执行前打印绝对路径 |
| 3 | 要跑会改环境的脚本 | 先 dry-run 或只读检查 | dry-run 输出符合预期 | 命令带 `--dry-run` 或先 `ls` |
| 4 | 引入新依赖 | 固定版本，写进依赖清单 | lock 文件有该版本 | `git diff` 里能看到 lock 变化 |

### 2.2 可运行
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 要合并代码 | 先跑 §1.2 已转真的档 | 退出码 0 | 交付说明附输出摘要 |
| 2 | 本地起服务调试 | 固定端口与启动命令 | 探活返回 200 或预期 JSON | `curl -fsS` |
| 3 | 需要常驻进程 | 用进程管理器或后台任务，不阻塞终端 | 有 PID 与日志路径 | 交付说明写启动/停止命令 |
| 4 | 改了启动/构建配置 | 同一提交更新本文件 §1.1/§1.2 | 文档与实测一致 | 按复核方式重跑 |
| 5 | 新任务开工 | 一任务一分支一 worktree（git init 后生效） | 分支名含任务号 | `git branch --show-current` |

### 2.3 数据不丢
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 要覆盖数据集/配置/实验记录 | 先快照或写新版本，不原地覆盖 | 旧版本仍可读 | 版本号/快照路径 |
| 2 | 要批量改数据 | 先 dry-run 出 diff 与计数 | 计数与预期一致 | diff 抽样人工看 |
| 3 | 删除数据/产物 | 走审批门，记录理由与范围 | 审批记录落盘 | §2.6 R4 |
| 4 | 写入训练产物 | 落到项目 artifacts/，文件名带版本 | 可追溯实验 ID | 文件名前缀含 exp-<NNN> |

### 2.4 信任边界校验
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 收到外部输入（API/文件/CLI/Agent 参数） | 在边界校验类型、范围、大小 | 非法输入返回 4xx 而非 500 | 边界测试用例 |
| 2 | 跨服务/进程调用 | 校验响应状态与载荷结构 | 失败有明确错误码 | 契约测试 |
| 3 | 渲染用户/数据集内容 | 转义或结构化渲染 | 无注入路径 | 前端组件测试 |
| 4 | 读外部文件/URL | 限制大小与协议，拒绝路径穿越 | 白名单外直接失败 | 单元测试 |

### 2.5 可观测
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 新增长任务/Job | 写结构化状态与阶段事件 | 状态可从库里还原 | Job 状态机 §3.4 |
| 2 | 新增外部调用 | 日志含 correlation id 与耗时 | 一次请求能串起来 | 日志可 grep |
| 3 | 训练/评测启动 | 落命令凭证（完整命令 + 版本 + git hash） | 能逐字复现 | §6.7 |
| 4 | 出现失败 | 记录错误码、输入摘要、堆栈 | 不看现场能定位 | 交付说明 |

### 2.6 训练工程红线
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| R1 | 想杀/重启在跑的训练、评测、导出进程或容器 | 不杀；交给 Job 状态机与 §3.4 的重试规则 | 进程与 checkpoint 保持 | 先看 job 状态与日志 |
| R2 | 想删改评测集，或把评测数据混入训练 | 评测集只读隔离；train/eval 重叠审计为发布前必跑 | 审计输出 0 条逐字重叠 | `ftflow audit` 退出码 0；缺分片时退 11（fail-closed） |
| R3 | Agent 想拼 shell 命令、改训练环境、绕过 Job Manager 直接起训练 | 只能调结构化工具；执行一律经 Runtime/Worker | 执行路径只有一条 | `grep -rn "shell=True"` 只命中 runtime |
| R4 | 想无审批执行破坏性/高成本动作 | 运行时：删数据/数据版本、付费批量生成、高成本 GPU 任务、发布模型；研发期：破坏性 schema/公共契约变更、引入新依赖/新服务、改训练环境。按项目权限审批 | 每类都有 approval 记录 | 审批表（§7.3 只做指针） |
| R5 | 想 `git add -A` 或提交权重/数据集/checkpoint | 只 add 显式文本路径；大文件进 `.gitignore` | diff 里无大文件 | `git diff --stat` |
| R6 | 训练/评测/导出进行时想再起 GPU 任务 | 同一 GPU 训练独占，GPU 类动作串行；本机 MPS 冒烟不占训练机 GPU 锁 | 无并发 GPU 任务 | `core/locks.py` 的 flock 锁表（`state/locks/`）；同工程并发退 17 |
| R7 | 想「顺手」改在跑进程引用的脚本/配置 | 改动只对下次启动生效，交付说明写明 | 当轮参数不变 | 命令凭证对比 |
| R8 | 续训 | 不改超参、不手动加载权重；从最新可恢复 checkpoint 起 | 命令凭证可比对 | 交付说明附凭证 |
| R9 | 改 LoRA rank | 先 merge 旧 adapter 再新建训练 | 不覆盖旧权重 | 产物目录 |
| R10 | 评测 | 走服务化 API，不解析 CLI stdout | 结果结构化落盘 | 评测报告路径 |
| R11 | 想直接在宿主起正式训练，或绕过 supervisor / 远端 agent 拉容器 | 正式训练只经 supervisor 或远端 agent 起容器；宿主只跑冒烟 | 容器外无正式训练进程 | `ps` + 镜像 digest |
| R12 | 工程目录要入库 | 生成即 `git init`；权重、数据集、checkpoint 不入库 | 仓库无大文件 | `git status` + 体积检查 |

## 3 架构契约

### 3.1 分层与依赖方向
三平面：控制面 `web/` 与 `src/ftflow/{api,core,supervisor}`，执行面 `src/ftflow/{runtime,adapters}`，支撑层 `src/ftflow/deploy`。不跨平面直连。`templates/` 属平台本体；`projects/` 下是生成物。
已落地：`src/ftflow/{cli,core,api,supervisor,adapters,runtime,deploy}`、`web/`、`tests/`。**未落地（规划中）**：`src/ftflow/agent/`（数据 Agent，模块 03）、`src/ftflow/infra/`（PostgreSQL/MLflow，v0.2）。

```text
web/                    React GUI（TS 独立构建）：只经 HTTP API 访问控制面
src/ftflow/cli/         命令行入口：init/new/import/export/run/eval/serve/distill；只做参数解析与调用
src/ftflow/api/         控制面入口：FastAPI 路由、鉴权、组合根装配；只做协议转换
src/ftflow/core/        领域核心：Canonical Spec、DSL 校验、Pipeline Compiler、Job 状态机、生成器、导出
src/ftflow/supervisor/  后台任务守护：拉起容器、心跳、重启与回收；状态写 workspace `state/`
src/ftflow/runtime/     执行面：蒸馏 Worker（`runtime/distill.py`）；只消费 Spec 与事件
src/ftflow/adapters/    训练引擎适配器：llamafactory（unsloth 顺延 M8）；固定版本 CLI + 独立进程
src/ftflow/deploy/      远程部署：SSH 通道、目标登记、agent 安装命令预览；不持有训练进程
templates/              生成器模板：工程骨架、脚本模板、recipe 模板、蒸馏配置；只被生成器读取
projects/               生成物（不入库，各自 git 仓库）
```

| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 写 import | 依赖只朝内：web → api → core；agent/supervisor → core；deploy → infra；infra/runtime/adapters 实现 core 接口；api→infra 只在组合根 | 无反向 import；业务代码不 import infra | fitness check（§1.3） |
| 2 | core 需要外部能力 | 在 core 定义 Protocol/Repository 接口，infra 实现 | core 无框架 import | `grep -rn "fastapi\|sqlalchemy" src/ftflow/core/` 为空 |
| 3 | runtime 需要读项目数据 | 读 Canonical Spec 或事件载荷，不读 api 的 DB 表 | 无跨平面直连 | code review |
| 4 | 需要新目录/新层 | 先改 §3.1 再建目录 | 树与仓库一致 | `find . -maxdepth 2 -type d` |

目录与引用三条：新增文件先找已有归属目录，不建平行目录；文件内相对引用落地时校验存在，引用不存在的路径算 bug；公共契约（Spec schema、事件名、API 路由）只在一处定义。

### 3.2 统一 DSL 与三入口
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 要加配置字段 | 先改 Pydantic Canonical Spec，再生成 JSON Schema 给前端 | 三入口都能读到同一字段 | schema 快照测试 |
| 2 | GUI/YAML/SDK 要实现同一能力 | 都编译到同一 Spec，执行逻辑只存在一处 | 执行分支只在 compiler/runtime 各一处 | code review |
| 3 | 底层引擎有独有参数 | 放 `backend_options`，不进统一协议 | 统一字段语义稳定 | Spec diff |
| 4 | 要做破坏性 schema 变更 | 写 ADR + 升 DSL 版本 + 给迁移函数 | 旧 YAML 可迁移或明确报错 | 迁移测试 |
| 5 | Spec 校验失败 | 返回字段级错误（JSON Pointer + 原因） | 错误能定位到字段 | 单测 |

### 3.3 插件与后端适配
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 接入新训练引擎 | 新增 adapter + 能力声明 + 契约测试；不改 core | core 无引擎分支 | `grep -rn "llamafactory\|unsloth" src/ftflow/core/` 只命中 `core/spec.py` 的 `backend` 字面量（统一协议要列出支持的后端）与 `core/{runner,sweep}.py` 的 `llamafactory.<属性>` 引用；core 内不得出现引擎名字面量分支 |
| 2 | 选择后端 | 只依据能力声明（task/method/精度/多卡/量化）与版本 | 不匹配时给出候选与原因 | 选择器单测 |
| 3 | 调用训练引擎 | 固定版本 CLI 或独立进程，不 import 内部实现 | 版本在 lock/镜像里钉死 | 命令凭证 |
| 4 | 引擎升级 | 先跑契约测试与冒烟，再更新版本串 | 契约测试全绿 | 版本变更记录 |

### 3.4 接口与事件
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 命名 HTTP 接口/事件 | `资源.动作` 或 `<domain>.<subject>.<action>`，名词复数 | 同类命名一致 | 路由清单 |
| 2 | 定义 Job 状态 | 只经 Job Manager 迁移：queued → running → succeeded/failed/cancelled；failed 只能人工 retry 回 queued（记审计） | 无绕过状态机的写状态 | 状态迁移单测 |
| 3 | 传事件载荷 | 只放值类型与 ID，不放连接/大对象 | 可序列化 | 类型检查 |
| 4 | 写操作与列表接口 | 写操作支持 `Idempotency-Key`，错误用 Problem Details（type/title/status/detail/instance）；列表用 cursor 分页，过滤/排序字段白名单 | 重试不重复执行；响应大小有上限 | 接口测试 |

### 3.5 Agent 边界
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| 1 | 设计 Agent 能力 | 只做理解、规划、生成 Spec、分析结果、诊断错误；不直接执行 | Agent 进程不持有训练进程 | 进程树 |
| 2 | Agent 要调用工具 | 走 MCP/结构化工具，参数有 schema 且校验 | 无自由 shell | 工具清单 |
| 3 | Agent 要写 | 三档：只读自动；可逆写自动 + 审计；不可逆/高成本按 §2.6 R4 审批 | 每次写有审计记录 | 审批表 |
| 4 | Agent 改了配置/数据 | 产出 diff，可回滚，不写隐藏状态 | diff 能贴进交付说明 | `git diff` |
| 5 | Agent 诊断失败 | 自动重试 ≤2 次（退避 30s/120s）；自愈只改白名单（batch / grad_accum / cutoff / 重试 / 回退 checkpoint），越界转人工；结论必须引用日志/指标/状态文件路径 | 无证据不下结论；白名单外无改动 | findings 格式 §6.6 |

### 3.6 生成物契约
平台产出的是可独立运行的训练工程（`projects/<name>/`），不是平台的一部分。
G1 不 `import ftflow`｜G2 `README` 三条命令在干净 venv 跑通｜G3 路径全相对工程根｜G4 引擎与依赖版本钉死｜G5 移走平台目录后仍能跑。违反任一条不得导出；验收 `ftflow verify <name> --standalone` 退出码 0。重新生成时对已存在文件出 diff，不静默覆盖手改。

## 4 代码规则
| # | 当 | 做 | 判据 |
| --- | --- | --- | --- |
| 1 | 命名 | 文件/模块 snake_case；类 PascalCase；常量 CONSTANT_CASE | 同类文件一致 |
| 2 | 写函数 | 单一职责；参数 ≤5，超出用请求对象；函数 ≤50 行 | 一眼能读完 |
| 3 | 写类型（Python） | 公开函数必须有参数与返回注解；Pydantic 模型做边界类型 | 静态检查无 error（待转真） |
| 4 | 写类型（TS） | `strict: true`；禁 `any` 逃逸，未知用 `unknown` 再收窄 | `tsc --noEmit` 无 error |
| 5 | 写注释与常量 | 注释只写「为什么」与坑；魔法数提取为具名常量或配置 | 注释不重复代码；无裸数字 |
| 6 | 留 TODO | 写成 `TODO(shortcut): 原因 + 触发条件` | 可 grep |
| 7 | 写完一段 | 删死代码、注释掉的旧实现、未用 import | diff 里没有 |
| 8 | 两处重复 | 第二次出现时抽公共函数/模块 | 重复块只一处 |
| 9 | 提交 | 一个提交只做一件事；message 写「为什么」 | `git log --oneline` 可读 |
| 10 | 写 API/契约 | 生成 OpenAPI/JSON Schema；破坏性变更才升主版本 | 契约文件进版本库 |
| 11 | 写前端组件 | 组件只做展示与交互；业务判定在 core/api | 组件里无业务规则 |

## 5 设计判据

### 5.1 极简阶梯
1. 能不写就不写：先确认现有能力是否已覆盖。
2. 能配置就不写代码。
3. 能一个函数就不建类。
4. 能一个模块就不拆服务。
5. 能复用依赖就不自研。
6. 前五步都不行，才写新抽象，并在交付说明写理由。

判据：每个新抽象都能在交付说明里指出前五步为何不够；写不出就撤。

### 5.2 SOLID 与模块判据
模块三条：一个模块一个公共 API，外部只 import 公共 API；包入口只做导出与装配，不写业务；循环依赖即拆接口，不靠延迟 import。SOLID 的可观察信号与检查见 `docs/guide/solid.md`。

### 5.3 MVP 边界与扩展点
自研只做五件：工程生成器（模板 + 契约校验）、统一 DSL/SDK、Pipeline Runtime、Agent Orchestration、Project/Experiment Lineage。训练引擎、实验追踪、存储复用开源。

| # | 当 | 做 | 判据 |
| --- | --- | --- | --- |
| 1 | 想加训练方法/引擎 | 首版只承诺 SFT/LoRA/QLoRA + 单机；GRPO/DPO/多节点走 ADR 另立里程碑 | 不在首版 spec 里 |
| 2 | 想抽第三层插件抽象 | 第二个 adapter 落地前不抽 SPI；第三个出现再抽象 | 无空转抽象 |
| 3 | 想做实验追踪 | 复用 MLflow，不自研指标/产物库 | 无自研 tracking 表 |
| 4 | 想上重型编排 | 先轻量 DAG Runner；Dagster 等按数据资产/血缘需求引入 | 有引入理由 |
| 5 | 想拆微服务/上 K8s | 先模块化单体；拆分要有证据（扩缩容/故障隔离/团队规模） | 有数据支撑 |
| 6 | 本机（macOS）验证 | 单测/API/GUI/CLI + ≤1B 小模型冒烟（CPU/MPS，跑通即停）；正式训练与显存结论在 Linux+NVIDIA 验证 | 冒烟日志留档；显存结论标明来自训练机 |

## 6 过程与产物

### 6.0 四学科一条链
跨模块改动走完整五段：需求 → 设计 → 计划 → 实现 → 验收；小改与单功能按 §6.1 减档。五段都有产物、都有出口判据，缺一段不进下一段。

| 段 | 产物 | 出口判据 |
| --- | --- | --- |
| 澄清 | spec 的「背景/目标/非目标/验收」 | 每条需求有 REQ-ID 与 GWT 判据 |
| 设计 | ADR `docs/adr/NNNN-<slug>.md`（不可逆/跨模块/新依赖才写）+ 图 | ADR 首行 `REQ:`；图有触发的 REQ/ADR |
| 计划 | plan（任务拆到可提交粒度） | 每条任务映射到 REQ-ID 与验收列 |
| 实现 | 代码 + 测试 | 门禁全绿；无未验证档与实现混写 |
| 验收 | 验收记录（四列：REQ/判据/结果/证据） | 判据逐条可复现 |

五条贯通：需求 ID 贯穿 spec/plan/测试名/验收记录；变更同链更新；图有归属；决策进 ADR；坑进 §1.3。阶段出口按五个视角各过一遍（需求/设计/实现/安全/成本），结论写进验收记录；未过不进下一阶段。

### 6.1 三档流程
- 小改（单文件、无契约变化）：读相关代码 → 改 → 跑门禁 → 交付。
- 单功能（一个模块内、有测试）：澄清 → 简版 spec → 实现 + 测试 → 门禁 → 验收。
- 跨模块（改契约/数据/分层）：完整 §6.0 五段 + ADR + 变更清单。

### 6.2 需求与验收句式
- 需求用 EARS：`当 <触发>，系统应 <行为>，以便 <价值>`。
- 验收用 GWT：`Given <前置> When <动作> Then <可观察结果>`。
- 每条需求一个 ID：`REQ-<域>-<序号>`（如 REQ-DATA-001），测试名与验收记录引用同一 ID。
- 验收判据必须可观察：有阈值、有输出、有命令。

### 6.3 图种与触发条件
- 新增跨模块调用/事件 → 时序图或流程图，标题带 REQ/ADR。
- 改分层/目录 → 组件图 + §3.1 树，标题带 ADR。
- 改数据流/管道节点 → 数据流图（节点 + 输入输出 + 缓存），标题带 REQ。
- 改状态机 → 状态图，标题带 REQ/ADR。不画没触发的图。

### 6.4 spec / plan / 验收
spec 骨架 13 节：背景、目标、非目标、角色、场景、功能需求、非功能需求、数据与契约、异常、依赖、参考（开工前检索记录，查不到写「已查，无」）、验收、开放问题。

spec 冻结五条：需求 ID 齐全；验收可执行；非目标写明；开放问题有 owner 与期限；变更走 §6.5。

模块级 spec 见 `docs/spec/modules/`：只写目标/范围/接口/验收，故事原文只存一份。

plan 只写「要做什么、怎么验、谁依赖谁」，每条任务映射 REQ-ID 并带「参考」行（命令或链接）；验收四列：REQ-ID / 判据 / 结果 / 证据（文件路径：命令输出、日志、截图）。

### 6.5 变更留痕
改需求、契约、数据模型、目录、依赖时，同一提交更新 spec/ADR/图/plan/测试；提交 message 写清「为什么改、影响谁、怎么回滚」。

### 6.6 多智能体协作
单人 + AI 审查模式：没有第二个人，评审由「换一个上下文的 agent」执行；不写需要第二个人才能执行的流程。

| # | 当 | 做 | 判据 |
| --- | --- | --- | --- |
| 1 | 拆并行任务 | 按写作用域拆，互不重叠；任务描述写清改哪些文件 | 无两方同改一文件 |
| 2 | 需要评审 | 起只读评审 agent，给 checklist 与 diff，不给结论 | 输出 PASS/FAIL + 证据 |
| 3 | 评审 agent 报告问题 | findings 写成「位置 + 问题 + 证据 + 建议」；同一问题两轮未闭环停下问人 | 不空转 |
| 4 | 长任务 | 一任务一分支一 worktree；合并前跑门禁 | 分支可回滚 |
| 5 | 合并前 | Lead 看完整 diff 与测试输出 | 不只看 agent 自述 |

### 6.7 生成物目录契约
每个生成的 Training Project 是独立目录（平台内存 `projects/<name>/`，`ftflow export` 后照此结构），结构固定：

```text
<project>/
  project.yaml                      # 项目清单：data/distill/runtime/model/training/evaluation/agent
  ftflow.lock                       # 生成器版本、模板 hash、引擎版本、镜像引用（G4 校验）
  .git/ .gitignore                  # 工程自身版本库；datasets/、artifacts/、checkpoint 不入库
  README.md requirements.txt launch.sh
  build_data.py                     # 数据管线：inspect → normalize → dedupe → quality_filter → split
  eval.py                           # 基座 vs adapter 评测
  train/{train.py,recipe.yaml}      # 薄封装训练入口（只拼 argv、起子进程、转发日志）
  serve/app.py                      # 推理服务
  datasets/{source,processed,validated}/
  pipelines/data_pipeline.yaml
  distill/{teacher.yaml,prompts,tasks,cache,traces,reports}/
  recipes/llamafactory_sft.yaml
  experiments/exp-<NNN>/            # 每次运行一个目录（cmd.json / summary.json / status.json）
  artifacts/{checkpoints,adapters,exports}/
  reports/{data_quality,evaluation,leakage,distill}.json
```

| # | 当 | 做 | 判据 |
| --- | --- | --- | --- |
| 1 | 生成项目文件 | 只写上述路径；不新建顶层平行目录 | 目录与契约一致 |
| 2 | 数据版本 | 快照不可变；新处理写新版本，记输入版本/参数/哈希 | 旧版本仍可读 |
| 3 | 训练产物 | 落 artifacts/，文件名带实验 ID | 文件名前缀含 exp-<NNN> |
| 4 | 长任务 | 由独立 Worker 启动；控制面只收状态/事件 | Agent 不持有进程 |
| 5 | 每轮运行 | 落五件套：最终权重、checkpoint、训练 CSV、run summary（summary.json）、命令凭证（cmd.json） | 缺一不叫完成 |
| 6 | 证据目录 | 只增不删；按实验/时间双维组织 | 历史可回溯 |

## 7 交付清单

### 7.1 提交前逐条勾
- [ ] §1.2 已转真的档全过，退出码 0；未验证档写明。
- [ ] 改动只碰任务范围内的文件；`git diff` 无意外文件。
- [ ] 新增/改动的契约同步更新 schema/文档/测试。
- [ ] 无未登记的 TODO(shortcut)、无死代码、无调试输出；数据/产物/权重没进 git。
- [ ] 交付说明按 §7.2 写全。

### 7.2 交付说明五行
1. 改了什么（文件/行为，一句话）。
2. 证据（命令、退出码、关键输出、测试数）。
3. 砍了什么 / 没做什么（范围与原因）。
4. 假设与风险（未验证项、环境限制）。
5. 回滚（怎么撤，命令或 commit）。

### 7.3 先问再做
审批与先问只有一份清单：§2.6 R4。命中任一即先问用户、留 approval 记录，再动手。

### 7.4 禁止
- 禁止编造命令、输出、测试结果；没跑过就写「未验证」。
- 禁止 `git add -A` / `git push --force` / 改历史。
- 禁止把密钥、token、真实用户数据写进代码/日志/文档。
- 禁止 Agent 直接执行 shell 拼串或持有训练进程。
- 禁止在跑训练时杀进程、改环境、起第二个 GPU 任务。
- 禁止用「跑起来没报错」代替类型检查与测试；禁止跨模块 import 内部实现、跨平面直连数据库。

### 7.5 开工前检索、收工后沉淀
开工前：在 `docs/`、`AGENTS.md`、已有 spec/ADR 里搜关键词；搜不到写「已查，无」，并记下查了什么。

收工后：设计 → `docs/design/`；决策 → `docs/adr/NNNN-<slug>.md`；方法 → `docs/guide/`；坑 → §1.3；操作步骤 → 根 `README.md`（不存在则建）；可复用的流程 → skill。

做成 skill 的三条件：有触发条件、有步骤、有验收判据与失败案例；一次性内容不做 skill。

## 模块 B 动态类型
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| B1 | 写公开函数/方法 | 参数与返回值都要类型注解；跨模块边界用 Pydantic/dataclass | 注解齐全 | mypy/pyright（待转真） |
| B2 | 收外部数据 | 在边界做运行时校验（Pydantic、显式断言） | 非法输入明确失败 | 边界测试 |
| B3 | 处理金额/权限/持久化/危险操作 | 写显式失败分支，不吞异常 | 失败路径有测试 | 分支覆盖 |
| B4 | 判断「类型对不对」 | 不靠运行没报错；靠注解 + 校验 + 测试 | 静态检查无 error | CI 门禁 |

## 模块 D 单人团队
| # | 当 | 做 | 判据 | 检查 |
| --- | --- | --- | --- | --- |
| D1 | 设计流程 | 不写需要第二个人才能执行的步骤（双人复核、交接会） | 一个人能独立跑完 | 走一遍流程 |
| D2 | 需要评审 | 换一个上下文（新会话/评审 agent）自查，按 checklist 看 diff | 有 PASS/FAIL 结论 | §6.6 |
| D3 | 需求/设计文档 | 放 `docs/{spec,design,adr,guide}/`；模块 spec 放 `docs/spec/modules/`，一个模块一份 | 一处能读全 | 同一主题只有一个目录 |
| D4 | 质量门禁 | 靠脚本与 CI，不靠记忆与自觉 | 命令可复制执行 | §1.2 |
