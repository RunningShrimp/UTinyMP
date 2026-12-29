# ftflow

双轮驱动的模型微调平台：保留小白 Web 引导，主轴为外部 Coding Agent 安全执行内核（`SKILL.md` / 精简 `/mcp`）+ G1–G6 独立工程交付 + 自租云卡管家；Agent 规划诊断，Runtime 执行。

- 产品定义：[docs/spec/modules/README.md](docs/spec/modules/README.md)（模块索引）；现行基线 [docs/spec/prd-v1.0.md](docs/spec/prd-v1.0.md)（历史基线 `docs/spec/prd-v0.2.md`）
- 技术架构：[docs/design/architecture.md](docs/design/architecture.md)
- 工程规则：[AGENTS.md](AGENTS.md)

## 快速开始

```bash
uv sync
uv run ftflow init
uv run ftflow new demo --goal "客服问答，中文"
uv run ftflow validate demo
uv run ftflow show demo --plan        # 看数据管线的计划与缓存键
uv run ftflow run demo                # 建数据（本机直接跑；加 --container 走 podman）
uv run ftflow verify demo --standalone
uv run ftflow project list            # 工程状态表：阶段、最近 run、磁盘、git 状态
```

`ftflow run` 每次产出一个不可变的数据版本 `datasets/processed/vNNN/`（splits +
`dataset.yaml`：父版本、步骤、参数、seed、工具版本、哈希、行数），并同步到
`datasets/validated/` 作训练入口；同一输入与同一参数重跑命中缓存、产物哈希不变，
改了输入就出下一版，旧版原样留着。结论看 `reports/summary.md`（一页），
`ftflow validate` 会查当前数据版本还在不在。

容器里跑（镜像版本钉死）：

```bash
uv run ftflow image build demo         # 构建运行镜像；带工程名就把 digest 钉进 Spec
uv run ftflow run demo --container     # 容器内建数据；GPU 走 CDI，仅 Linux+NVIDIA
```

`image build demo` 会把 `podman image inspect` 的 digest 写进 `project.yaml` 的
`runtime.image_digest`，运行时镜像引用变成 `image@sha256:…`——跑的就是校验过的那个镜像。
macOS 上容器内只有 CPU（MPS 透不进去），要跑 MPS 冒烟就用宿主模式（不加 `--container`）。

训练与评测（本机 MPS 冒烟，先按 [docs/guide/local-training-smoke.md](docs/guide/local-training-smoke.md) 配好本地模型）：

```bash
FTFLOW_LLAMAFACTORY="$PWD/.cache/train-venv/bin/llamafactory-cli" uv run ftflow train demo
FTFLOW_LLAMAFACTORY="$PWD/.cache/train-venv/bin/llamafactory-cli" uv run ftflow train demo --method lora
FTFLOW_LLAMAFACTORY="$PWD/.cache/train-venv/bin/llamafactory-cli" uv run ftflow train demo --preflight
FTFLOW_PYTHON="$PWD/.cache/train-venv/bin/python" uv run ftflow eval demo
uv run ftflow audit demo && uv run ftflow report demo
```

训练前平台做两件事：**把模型 id 解析到本地快照**（先找 `ftflow pull` 下到 `cache/models/`
的，再找 ModelScope/HF 缓存；找到就把路径写进 `experiments/exp-NNN/recipe.yaml` 与
`cmd.json` 的 `model` 段）；**起跑前预检**（微调方式、引擎版本、有没有卡：qlora 缺
bitsandbytes 退 10 并提示 `--method lora`，引擎版本与 `ftflow.lock` 不符就拒并给安装命令，
没有加速器报 `NO_GPU`）。`--preflight` 只检查不起跑（全过退 0、不过退 10），
`--allow-cpu` 是显式选择：没卡时只做 CPU 冒烟。`--method` 只改这次运行的配方副本，
不动 `project.yaml`。

交付与蒸馏：

```bash
uv run ftflow export demo --to ./deliverable   # 拷出可交付目录（不带数据与产物）
uv run ftflow import wrapped --source ./train.sh  # 接管已有训练脚本，原脚本不改
uv run ftflow pull demo --model                # 把模型下到 workspace 的 cache/models/
uv run ftflow distill plan demo                 # 估算成本（不发请求）
uv run ftflow distill run demo --limit 3        # 合成；无 key 时用 --fixture 回放
uv run ftflow distill status demo
uv run ftflow distill build demo --version v001 # 打成可训练数据集
```

远端派发（本机生成、远端训练；远端跑的是工程自带薄封装，平台不持有远端进程）：

```bash
uv run ftflow target add gpu-01 --host 10.0.0.5 --user rs   # 登记目标
uv run ftflow target test gpu-01                           # 首次连接要确认主机指纹，退出码 18
uv run ftflow target test gpu-01 --accept-new-host-key      # 核对指纹无误后确认，指纹写进目标记录
uv run ftflow target deploy gpu-01                         # 装 agent 并自启（systemd --user，回退 nohup）
uv run ftflow train demo --target gpu-01                   # 同步 → 派发 → 等远端跑完 → 回收产物
uv run ftflow train demo --target gpu-01 --detach          # 派完就回；远端继续跑
uv run ftflow target collect gpu-01 <job-id>               # 重连：远端跑完后把产物收回来
uv run ftflow target status gpu-01                         # agent 是否在跑、端口与版本
```

远端在 `~/.ftflow/runs/<job-id>/` 建同构目录：代码、配方、数据版本（`datasets/validated`
与 `datasets/processed`）和本次运行的配方副本都同步过去，训练产物按 manifest（相对路径 +
sha256）拉回本地并校验；已有的产物不覆盖，缺的重传。本机断线不影响远端任务，重连后
`target collect` 补收。

联系不上远端超过 60 秒，任务标 `lost`（退出码 13）：不算成功也不算失败，本机保留最后日志，
同工程不再起第二个（不重复启动）。`ftflow status` 能看到 `lost`；agent 回来后
`target collect` 把产物收回来并落终态；`ftflow stop <job-id>` 停远端任务（agent 先 SIGTERM，
宽限后 SIGKILL），远端联系不上时只取消本地任务并说明远端可能还在跑。

远端任务用**目标登记的解释器**跑，模型由远端自己解析（配方里不留本机快照路径）；
引擎装在独立 venv 时，平台把该 venv 的 `bin` 加进任务 PATH，薄封装才找得到 `llamafactory-cli`。

工程的 `runtime.mode` 写成 `container` 时，远端起 podman 容器而不是宿主进程：镜像在**目标机上**构建（控制面是 macOS/arm64、目标机是 x86_64，本机镜像搬不过去），digest 钉在 Spec 的 `runtime.image_digest`，派发前核对；GPU 映射先试 CDI，不通就退到显式设备绑定（设备节点 + 宿主驱动库只读挂），两种都不通才退 10——不静悄悄退回 CPU（ADR-0011、ADR-0012）。

镜像名就是 Dockerfile 名：`docker/<name>.Dockerfile`。`ftflow-runtime` 是数据段镜像（跑数据管线），`ftflow-train` 是训练镜像（python:3.12-slim + torch 2.15.0 CPU 轮子 + LLaMA-Factory 0.9.5）。远端连不上 huggingface.co，模型统一从 ModelScope 拉，缓存挂在远端 `~/.ftflow/cache`；目标机没有能用的 GPU 时把 `runtime.gpu` 写 `none`，容器在远端 CPU 上真训练，链路一样通（ADR-0013）。

agent 自报**代码指纹**（`ftflow/agent/` 子树的内容哈希）：版本号在开发周期里一直不变，只比版本号发现不了远端跑着旧代码。`target deploy` 靠指纹判断要不要重启升级，派发前指纹对不上就退 18 并指路去 `deploy`（ADR-0010）。

盯着后台任务（不用另开 tmux）：

```bash
uv run ftflow run demo --detach                 # 丢到后台
uv run ftflow status                            # 任务表：阶段、步数、loss、显存、退出码
uv run ftflow status --watch                    # 持续刷新任务表，Ctrl-C 退出
uv run ftflow logs <job-id> -f                  # 跟日志新行，任务结束就自己收
uv run ftflow daemon start                      # 常驻 supervisor：接管在跑的任务
uv run ftflow daemon status                     # PID、托管任务数、容器 ID、最近心跳
uv run ftflow daemon stop                       # 只停 supervisor，在跑的任务不受影响
```

`ftflow status` 的 `STEP`/`LOSS`/`lr`/`epoch`/耗时/`ETA` 列与 `--json` 里的 `metrics` 来自引擎日志；
`VRAM(MiB)` 与 GUI 的显存折线来自 nvidia-smi 采样，无卡或未采样时显示 `—`，不猜。

supervisor 被误杀（`kill -9`）后再 `ftflow daemon start`：它会扫 `state/` 重新接管，
**已在跑的容器不重启**，只重新挂心跳。

训练挂了会自愈：日志命中 OOM 时只改白名单内的超参（`batch_size` 减半、
`grad_accum` 翻倍、`cutoff_len` 降到上限内），改动写进 `recovery.json` 与 `git diff`；
白名单内没得改了就停下等人工审批（退出码 6），不擅自改方法/精度/模型。

工程归档与恢复（代码与配置进 git，数据与实验不进）：

```bash
uv run ftflow project show demo                  # Spec 摘要、数据版本、最近 run、锁文件漂移、可用磁盘
uv run ftflow project archive demo --yes        # 看 diff → 提交 → 打 archive/<日期> tag
uv run ftflow project restore demo archive/2026-11-04 --yes   # 只恢复代码与配置
uv run ftflow project unarchive demo            # 取消归档标记（tag 保留）
```

归档记录写在 `registry/projects.yaml`（状态、tag、数据版本指纹）；恢复时按指纹校验数据，
缺数据或对不上会给拉取命令。

生成工程时装了 `pre-commit` 钩子：超过 1 MiB 的文件与权重后缀（`.safetensors`、`.bin`、`.gguf` 等）
一律拒绝提交，提示放到 `artifacts/` 或走内容寻址缓存——权重进版本库会把仓库撑爆。

数据画像与 Agent 提案（只读数据、只写提案，不执行）：

```bash
uv run ftflow new demo --data raw.jsonl        # 导入数据并自动出画像
uv run ftflow data profile demo                # 数据变了就刷新画像
uv run ftflow agent data demo --dry-run        # schema 提案 → agent/proposals/demo/schema-v1.yaml
uv run ftflow agent data demo --plan           # 清洗提案 + diff → agent/proposals/demo/cleaning-v1.yaml
uv run ftflow agent apply demo cleaning-v1.yaml            # 确认后落管线并重建数据
```

按清单收集数据来源（本地目录 / HTTP URL / ModelScope id）：

```bash
# 清单默认在 projects/demo/datasets/source/collect.yaml，只写来源元信息与许可证
uv run ftflow agent data demo --collect       # 落 datasets/source/<id>/，写 sources.lock 与来源清单
uv run ftflow agent data demo --collect --approve   # 单次 > 2 GB 或付费来源要显式批准（否则退 6）
```

收集只拉齐并登记，**不自动删重复行**：跨来源重复率写进 `reports/collect.json`，删哪部分由人决定。

提案落在 workspace 的 `agent/proposals/<name>/`，每条结论都带证据路径（`源文件:行号#字段路径`）；含删除类步骤时标
`requires_approval: true` 并给影响行数估算。提案**不执行**；`agent apply` 才执行，而且要先
人工确认（或 `--yes`）：改前留快照（旧 Spec、旧管线、旧数据集），改后写审计
`agent/audit/demo.jsonl`（提案 id、批准时间、命令、产物哈希）。
提案 / 审计 / 快照都写在 workspace 的 `agent/`，不落生成工程（G6，见 AGENTS.md §6.7 #7/#8、ADR-0004）。

对话式工作流（M1，规格与冻结契约见 [docs/spec/modules/11-chat.md](docs/spec/modules/11-chat.md)）：对话框里描述训练诉求，agent 走「澄清 → 简报确认 → 工程生成 → 部署起训」最小闭环，审批红线与 CLI 完全一致。

```bash
uv run ftflow chat                        # 交互 REPL：首条输入新建会话，接管旧会话加 --cid
uv run ftflow chat send --new "把客服工单分类微调到 exact-match 0.6 以上"   # 非交互：新建会话并发出首条诉求
uv run ftflow chat list                   # 列出最近会话（state/stage）
```

控制面与前端：

```bash
pnpm -C web build                       # 一次性构建，产物 web/dist
uv run ftflow web --port 8010           # 一条命令：界面 + /api，默认只绑 127.0.0.1
pnpm -C web dev                         # 可选：http://127.0.0.1:5173，热更新，/api 代理到 8010
```

`ftflow web` 自动托管仓库里的 `web/dist`；也可用 `--static <dir>` 指定。没构建时只提供 API。
dev 模式（`pnpm -C web dev`）必须 `ftflow web --port 8010`：`web/vite.config.ts` 把 `/api` 固定代理到 8010，
不带 `--port 8010` 时 `ftflow web` 默认监听 8000，代理会指向一个没有监听的端口。
控制台能看工程、Spec 与任务，也能一键启动（数据构建 / 训练）、停止任务、SSE 实时跟日志；
每个按钮都给出等价 CLI 命令预览。危险动作（删数据、批量付费生成）仍走 CLI 审批。

全部命令支持 `--json`（输出 `{ok, code, message, hint, data}`）与 `--compact`（严格压缩至 `<= 4096` UTF-8 字节；流式/交互式命令 `ftflow status --watch`、`ftflow logs <job-id> -f` 与交互 `ftflow chat` 拒绝 `--json`/`--compact` 并退 `2`）；21 个退出码唯一真源为 `src/ftflow/core/errors.py`。

## 外部 Coding Agent 接入

- **技能文档**：[skills/ftflow/SKILL.md](skills/ftflow/SKILL.md)（agentskills.io 标准，定义 L1/L2/L3 分级、R1–R6 安全红线与 `--compact` 命令速查，测试与真实 CLI parser 1:1 对齐）。
- **`--compact` CLI**：`roi`、`rft`、`ingest`、`traces`、`autoresearch`、`upgrade`、`distill-v2`、`cloud` 等命令均继承 `--json` 与 `--compact`（`<= 4 KB`），仅开放 L1 只读/规划/离线评分与 L2 可逆数据导入，严禁直启训练或云卡开机。
- **可选精简 `/mcp`**：控制面默认开启 `POST /mcp`（`protocolVersion: "2025-03-26"`，关闭须显式设 `FTFLOW_MCP_ENABLED=0`），仅暴露 9 个粗粒度工具（不暴露内部 `TOOL_REGISTRY`），强制回环校验、`--token` Bearer 鉴权、响应脱敏压缩 `<= 4 KB`，L3 动作仅写入 `chat.db` 待人工审批（详见 `docs/adr/0036-v20-autoresearch-mcp-traces-upgrade-and-distill2.md`）。

## 多引擎与 `llama.cpp b13801` 导出

- **多引擎适配器**（ADR-0035）：支持 `llamafactory`、`unsloth_trl` 与 Apple Silicon `mlx` 独立进程/CLI 适配，引擎选择由能力声明驱动，`core/` 非 `spec.py` 零引擎字面量分支。
- **GGUF / Ollama 导出清单**：`src/ftflow/core/llama_cpp.py` 钉死 `ggml-org/llama.cpp` tag `b13801` 四平台（`darwin-arm64` `.tar.gz`、`linux-x86_64`、`linux-arm64`、`windows-x86_64`）与 `convert_hf_to_gguf.py` 官方核验 SHA-256 摘要，并附 fail-closed 安全下载与校验逻辑（离线可用 `FTFLOW_LLAMA_CPP_DIR`）。

## 桌面端壳体（M4-B）与本地 CI

- **桌面端外壳**（ADR-0037）：`desktop/` 基于 Tauri 2 + `python-build-standalone` + `uv`（严禁 PyInstaller `--onefile`）；纯 Rust 标准库核心 `desktop/crates/ftflow-desktop-core`（零外部 crate）托管子进程并实现 R1 安全退出（仅 `SIGTERM` Web 控制面，在跑训练任务不受扰）；三端安装包与 SignPath 签名待联网 CI 验证（见 `AGENTS.md §1.3`）。
- **本地 CI 入口**：

```bash
bash scripts/local_ci.sh [host|act] [all|web|desktop-core|backend-static|backend-test]
```

## 命令

`init [--force]` / `new [--goal] [--model] [--data]` / `list` / `validate` / `show --plan` / `select [--target] [--apply]` / `verify --standalone` / `regenerate` / `run [--detach] [--container]` / `train [--detach] [--method] [--preflight] [--allow-cpu] [--target]` / `up <name> [--target] [--eval] [--dry-run] [--yes]` / `eval [--detach] [--adapter]` / `audit` / `report` / `serve [--port] [--detach]` / `sweep` / `model export <name> [--format] [--adapter] [--out] [--quant] [--ollama-name] [--register] [--dry-run]` / `doctor [--target] [--fix] [--yes]` / `import <name> --source` / `export <name> --to` / `distill plan|run|status|report|build` / `data profile <name>` / `pull <name> --model` / `agent data <name> --dry-run|--plan|--collect [--approve]` / `agent apply <name> <proposal> [--yes]` / `chat [--cid]` / `chat send [--new] [--title]` / `chat list [--limit]` / `target add|list|test|remove|plan|deploy|status|collect` / `deploy <target> [--python] [--force] [--accept-new-host-key]` / `project list|show|archive|unarchive|restore` / `web [--port]` / `status [--watch]` / `logs <job-id> [-f]` / `daemon start|stop|status` / `retry <job-id>` / `stop <job-id>` / `save` / `archive` / `image build [name]` / `roi` / `rft presets|test` / `ingest engines|doc` / `traces parse|import` / `autoresearch plan|status` / `upgrade plan|compare` / `distill-v2 plan|ruler` / `cloud providers|offers|plan`

## 开发

```bash
uv run ruff check .
uv run mypy
uv run pytest
pnpm -C web build        # tsc --noEmit + vite build
```

沙箱内 `~/.cache/uv` 与 `~/.local/share/uv` 不可写，需要：

```bash
export UV_CACHE_DIR=.cache/uv
export UV_PYTHON_INSTALL_DIR=$PWD/.cache/uv-python
```

## 目录

```text
src/ftflow/            控制面、执行面与适配器（见 AGENTS.md §3.1）
web/                   React 19 + TypeScript + Vite 8 控制台（工程/Spec/任务写操作 + SSE + 对话）
desktop/               M4-B 桌面壳（Tauri 2 + 纯标准库 ftflow-desktop-core，守 R1）
skills/                外部 Coding Agent 技能文档（SKILL.md）
tests/                 Python 用例
templates/project/     工程骨架与脚本模板
docs/                  产品、设计、ADR 与指南
```

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)。
