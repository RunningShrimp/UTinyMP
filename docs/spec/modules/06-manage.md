# 06 后台托管与工程管理

| 项 | 取值 |
| --- | --- |
| 模块 | 06-manage |
| 故事 | US-MGR-001、US-MGR-002、US-MGR-003、US-MGR-004、US-MGR-005、US-MGR-006（6 个） |
| 里程碑 | M2（2 周） |
| 代码 | `supervisor/` `api/` |
| 上游依赖 | 04 执行 |
| 被谁依赖 | 10 GUI、09 远程 |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

训练可以关终端继续跑：后台拉起、心跳与状态、有限自愈、工程列表与归档、容器化。

## 范围

- 含：`--detach`、supervisor 心跳、重启 3 次 + Agent 白名单修复、list/show/archive、Podman 容器、每工程独立 git。
- 不含：远端容器（09）；删除工程（v0.2）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| CLI | `ftflow run --detach` / `project list|show|archive` / `image build [name]` |
| 状态 | `state/` 落盘；重启后可从状态恢复 |
| 退出码 | 容器运行时不可用 16；同工程已有 run 在跑 17 |

## 验收

| 判据 | 证据 |
| --- | --- |
| M2 | `--detach` 断终端不中断；重启 3 次策略生效；`project list` 可见 git 状态（§13）；`project show` 可见 Spec、数据与漂移——五条均已达成（0.5B 10 步冒烟步骤见 `docs/guide/local-training-smoke.md`）；daemon 误杀后重新接管（容器不重启）已实测 |
| 自愈 | 只改白名单参数，越界转人工 | **已达成**：OOM 才自愈，改 `batch_size`/`grad_accum`/`cutoff_len` 三项并写 before/after；白名单用尽则停下等审批（退出码 6），不擅自改方法/精度/模型 |
| 归档与恢复 | 归档有 diff 与确认；恢复只动代码与配置；缺数据给命令 | **已达成**：`ftflow project archive` 先列未提交改动、人确认后提交并打 `archive/<日期>` tag，登记表记状态与数据指纹；`ftflow project restore <name> <tag>` 只恢复已跟踪文件，数据缺失或对不上时给 `ftflow agent data <name> --collect` / `ftflow import` 命令；pre-commit 钩子拒大文件与权重已实测 |
| 容器 | 本机容器 CPU 冒烟，GPU 只承诺 Linux+NVIDIA | **本机 CPU 冒烟已达成**：`ftflow image build demo` 打印 digest 并钉进 Spec（`runtime.image_digest`），`ftflow run demo --container` 用 `image@sha256:…` 跑通（status 显示 `data.build.container succeeded`），输出含 macOS「容器内只有 CPU」提示；**GPU（CDI）路径未实测** |

## 实现状态（2026-11-04）

| 故事 | 状态 | 说明 |
| --- | --- | --- |
| US-MGR-001 一键后台启动 | 已实现 | `--detach` 起独立会话；同工程并发退 17（`core/locks.py` 的 flock 锁表）；podman 缺失退 16 |
| US-MGR-002 后台监督与状态 | 已实现 | 心跳（`state/heartbeat/<job>.json`）、`ftflow stop`（SIGTERM→10 秒→SIGKILL→cancelled）、`ftflow logs <job-id> -f`、`ftflow status --watch` 已落地；常驻 supervisor 由 `ftflow daemon start/stop/status` 管：status 给 PID、托管任务数、各任务容器 ID 与最近心跳，误杀后重新 start 扫 `state/` 接管（已在跑的容器不重启，只重新挂心跳），stop 只停 supervisor 不动在跑的任务 |
| US-MGR-003 自动重启与 Agent 诊断 | 已实现 | 有界重启已实现（读 `runtime.restart.max` 与 `backoff_s`，退避 10/30/60，重启写审计，耗尽出 `diagnosis.md`）；白名单自愈已实现：日志命中 OOM 时按白名单改 `batch_size` 减半、`grad_accum` 翻倍、`cutoff_len` 降到上限内，Spec 与配方一起改，每次改动写 before/after 与理由（`recovery.json` + 任务事件 + `git diff`）；白名单内没得改了就停下等人工审批，退出码 6，`diagnosis.md` 写明要人决定 |
| US-MGR-004 工程列表与健康 | 已实现 | `ftflow project list`（`ftflow list` 是同一入口）每行给出名称、阶段（empty/data/trained/evaluated/invalid）、最近 run 状态、磁盘占用、git 是否干净、最近提交时间；`ftflow project show <name>` 给 Spec 摘要、数据版本指纹、最近 5 个 run、锁文件漂移（生成器版本/模板 hash/引擎版本）与可用磁盘（低于 10 GB 给清理建议）；`--json` 给结构化字段 |
| US-MGR-005 归档、恢复与 git 版本 | 已实现 | 生成即 git init + 首提交、`ftflow save` 已实现；`ftflow project archive\|unarchive\|restore` 已实现：归档先给 diff、人确认后提交并打 `archive/<日期>` tag（同日重名加序号），登记表 `registry/projects.yaml` 记状态/tag/数据版本指纹；restore 只恢复代码与配置（数据与实验不动），按指纹校验数据，缺数据给拉取命令；**pre-commit 钩子已装**：生成工程时把 `templates/project/hooks/pre-commit` 写进 `.git/hooks/`，超过 1 MiB 的文件与权重后缀（`.safetensors`/`.bin`/`.gguf` 等）一律拒绝提交，并提示放 `artifacts/` 或走内容寻址缓存 |
| US-MGR-006 容器化执行 | 部分实现 | `ftflow image build` 与 `run --container` 可用；**镜像 digest 已能钉死**：`ftflow image build <name>` 构建后取 `podman image inspect` 的 digest，写进 Spec 的 `runtime.image_digest`，同时同步 `ftflow.lock` 的 runtime 段（锁里记着镜像引用），运行时镜像引用变成 `image@sha256:…`（钉 digest 不改运行模式，仍按 `runtime.mode` 决定宿主还是容器）；**GPU 已接 CDI**（Linux 上 `--device nvidia.com/gpu=all`，可用 `runtime.gpu` 指定卡号），macOS 明确提示「容器内只有 CPU、MPS 不可透传」并建议宿主模式；**未做**：CDI 路径未在训练机实测（本机 macOS 无 NVIDIA），digest 只对本地构建的镜像有效（跨机拉取未做），运行镜像内仍无引擎 |

**与 PRD 的偏差**：PRD 说「数据版本按 `ftflow.lock` 校验」；这里把数据指纹记在登记表 `registry/projects.yaml` 的归档条目里（`ftflow.lock` 是生成物，重渲染会冲掉数据段）。行为一致：恢复时按指纹校验，缺数据给拉取命令。

## 用户故事（原文）

#### US-MGR-001 一键后台启动（P0）

**作为** 工程师，**我想** 一条命令把训练丢到后台，**以便** 关掉终端去干别的。

- Given 校验通过且 `runtime.mode: container` 的工程与可用的 podman，When `ftflow run cs-bot --detach`，Then 2 秒内返回 run-id 与日志路径，容器在后台启动，`status.json` 进 running。
- Given 关掉终端或断 SSH，When 60 秒后查看，Then 任务仍在跑，心跳 10 秒内更新，`ftflow status` 能读到步数与 loss。
- Given 同一工程已有 run 在跑，When 再 `--detach`，Then 拒绝，退出码 17，提示先 `ftflow stop` 或等结束。
- Given podman 未安装或 machine 未启动，When run，Then 报 `NO_CONTAINER_RUNTIME` 并给安装/启动命令，退出码 16。

#### US-MGR-002 后台监督与状态（P0）

**作为** 工程师，**我想** 平台自己盯着后台任务，**以便** 不用另开 tmux。

- Given supervisor 在跑，When `ftflow daemon status`，Then 显示 supervisor PID、托管任务数、各任务容器 ID、最近心跳。
- Given 一个后台 run，When `ftflow logs exp-001 -f`，Then 5 秒内看到新行；When `ftflow stop exp-001`，Then 先 SIGTERM，10 秒未退再 SIGKILL，`status.json` 落 cancelled，保留最近 checkpoint。
- Given supervisor 被误杀，When `ftflow daemon start`，Then 扫 `state/` 重新接管：已在跑的容器不重启，只重新挂心跳。

#### US-MGR-003 自动重启与 Agent 诊断（P0）

**作为** 工程师，**我想** 夜里挂了自己能爬起来，**以便** 早上来看到的是结果不是尸体。

- Given 后台任务非零退出，When supervisor 捕获，Then 按 10/30/60 秒退避重启，最多 3 次，`recovery.json` 记每次退出码、日志摘要与动作。
- Given 日志显示 OOM，When 第 1 次重启前，Then 内置 agent 只在白名单内修：batch_size 减半、grad_accum 翻倍（保持等效 batch）、cutoff_len 降到上限内；每次改动写 before/after 与理由。
- Given 第 3 次仍失败，When 结束，Then 终态 failed，产 `diagnosis.md`（证据、结论、建议），不再重启。
- Given agent 想改方法、精度或换模型，Then 白名单外一律停下等审批，退出码 6，不擅自改。

#### US-MGR-004 工程列表与健康（P0）

**作为** 工程师，**我想** 一屏看完手上有哪些工程、哪些在跑、哪些坏了，**以便** 不用翻目录。

- Given 多个工程，When `ftflow project list`，Then 每行显示名称、阶段、最近 run 状态、磁盘占用、git 是否干净、最近提交时间。
- Given `ftflow project show cs-bot --json`，Then 输出 Spec 摘要、数据版本、最近 5 个 run、锁文件与引擎版本是否漂移、可用磁盘。
- Given 磁盘剩余 < 10 GB，When list，Then 该行标警告并给清理建议（cache / 旧 experiments）。

#### US-MGR-005 归档、恢复与 git 版本（P0）

**作为** 工程师，**我想** 工程像代码一样可回滚、可归档，**以便** 半年后还记得当时改了什么。

- Given `ftflow new`，When 生成工程，Then 自动 `git init` 并提交首个 commit；`.gitignore` 排除 datasets/、artifacts/、checkpoint；提交信息含生成器版本。
- Given 工程有未提交改动，When `project archive`，Then 先展示 diff；确认后打 tag `archive/<date>`，registry 标 archived，数据与实验不动。
- Given `project restore cs-bot archive/2026-11-03`，Then 只恢复代码与配置，数据版本按 `ftflow.lock` 校验，缺数据给拉取命令。
- Given 权重或大数据被 `git add`，Then pre-commit 拒绝，提示放 artifacts/ 或走内容寻址缓存。

#### US-MGR-006 容器化执行（P0）

**作为** 平台工程师，**我想** 训练跑在钉死版本的容器里，**以便** 换台机器结果不飘。

- Given Linux + NVIDIA，When `--container`，Then 用 digest 钉死的镜像，GPU 走 CDI（`--device nvidia.com/gpu=all`），rootless 运行。
- Given macOS M4，When `--container`，Then 明确提示容器内只有 CPU（MPS 不可透传），默认改用宿主模式跑 MPS 冒烟。
- Given 同一镜像 digest，When 两台机器跑同 Spec，Then Python 与引擎版本一致，差异只剩硬件。

## 风险

- supervisor 写成第二套业务 → 只拉起与回收，不写业务状态。
