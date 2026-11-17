# 09 远程部署

| 项 | 取值 |
| --- | --- |
| 模块 | 09-remote |
| 故事 | US-REMOTE-001、US-REMOTE-002、US-DEPLOY-001、US-DEPLOY-002、US-DEPLOY-003、US-DEPLOY-004（6 个） |
| 里程碑 | M5（1.5 周） |
| 代码 | `deploy/` |
| 上游依赖 | 04 执行、06 后台 |
| 被谁依赖 | 10 GUI |
| 基线 | PRD v0.2.3（2026-11-03） |

## 目标

把训练运行时装到远端 GPU 机器上，本地只发指令、收状态。

## 范围

- 含：目标登记、SSH 通道、远端 agent 安装升级、派发与回收、故障回收、版本握手。
- 不含：远端 GUI、多机调度（v0.2 以后）。

## 对外接口

| 面 | 契约 |
| --- | --- |
| CLI | `ftflow target add|list|test|remove|plan|deploy|status|collect`；`ftflow deploy <target> [--python] [--force] [--unit auto|systemd|nohup] [--accept-new-host-key]` 安装并自启；`ftflow train <name> --target <alias> [--detach]` 派发，`ftflow target collect <alias> <job-id>` 回收，`ftflow stop <job-id>` 停远端任务 |
| 契约 | 只部署训练运行时；agent 绑 localhost，控制面不开隧道，用「ssh + 远端 python urllib」调 agent；systemd --user 回退 nohup；平台不持有远端进程；联系不上 60 秒标 `lost`（仍算在跑，不重复启动），重连后可落终态；主机公钥钉在平台自管的 `~/.ftflow/known_hosts`，首次连接展示指纹要人工确认，确认后指纹写进目标记录，指纹变了退 18；agent 自报代码指纹，deploy 靠它发现远端跑着旧代码并升级，派发前指纹不一致就拒派；工程的 runtime.mode=container 时远端起 podman 容器（镜像在目标机上构建、digest 跨机钉死、GPU 映射先试 CDI 不通就退显式设备绑定，两种都不通就退 10）；镜像名即 Dockerfile 名（`docker/<name>.Dockerfile`），训练镜像装 LLaMA-Factory；远端模型走 ModelScope（目标机到 huggingface.co 不通），模型缓存落在挂进去的 `~/.ftflow/cache` |
| 退出码 | 远程目标不可达 13；部署或主机指纹校验失败 18；版本不匹配拒绝派发并给升级命令 |

## 验收

| 判据 | 证据 |
| --- | --- |
| M5 | 一台远端装好 agent 并跑完一次训练（§13） |
| 探测与安装（已达成） | 本机 sshd：`target test` 退出 0；`deploy local` → ready，status 显示 pid/port/0.1.0，`/health` ok；版本不符退 18，端口 2222 退 13。Linux（gpu198，训练中）：`deploy --unit systemd` → 单元 active，MainPID 与 `/health` 一致，agent 0.3% CPU / 23 MB，不占 GPU。2026-11-05 复核：同一台机 `target test` 退出 0（Linux / Python 3.14.4 / nvidia-smi 在位 / agent 目录存在），单元仍 active、端口 44251 |
| 凭据 | 密码只进 keyring；token 600 |
| 回收 | 断连后远端任务可回收/接管 |
| 派发与回收（已达成，2026-11-05；2026-11-17 复核更新） | 本机 ssh 到 localhost 当目标：`target deploy local` → ready（nohup，端口 58273）；`train demo --target local` 退出 0，任务表 KIND `train.remote`，`LOSS` 0.42 从回传的日志解析；远端 `~/.ftflow/runs/<job-id>/` 有同构目录（`train/`、`datasets/`、`experiments/exp-NNN/`）；`artifacts/adapters/exp-NNN/adapter_model.safetensors` 本地与远端 sha256 一致（f38804da…a8c67）；`--detach` 后 `target collect local <job-id>` 回收 2/2 个文件并把日志写回 `state/logs/`。~~未验：真实 GPU 机上的训练、断线心跳与事件补发、容器化派发~~ → 全部已验（2026-11-16/17）：GPU 容器真训练（0.633 s/步）、失联判定与重连补收（真实远端机实测）、容器化派发（CPU+GPU 镜像）、chat 终态对账与 daemon 终态事件补发 |
| 失联与恢复（已达成，2026-11-05） | 联系不上远端 60 秒后任务标 `lost`（退出码 13）：不算成功也不算失败，本机保留最后日志，同工程不再起第二个（不重复启动）；`target collect` 重连后远端跑完就把产物收回来，状态从 `lost` 落回终态；`ftflow stop <job-id>` 对远端任务走 agent（SIGTERM→宽限→SIGKILL），远端联系不上时人工取消本地任务并说明远端可能还在跑。证据：`tests/test_dispatch.py` 的失联用例 + `tests/test_jobs.py` 的状态迁移用例 |
| 主机指纹（已达成，2026-11-05） | 首次 `target test local` 退 18 并显示 `SHA256:<redacted>`（与 `ssh-keygen -lf` 输出一致）；加 `--accept-new-host-key` 后连通，指纹写进 `state/remotes.json` 的 `fingerprint`/`fingerprint_at`，之后不用再确认；改了 known_hosts 公钥后退 18 并同时打出两个指纹；对 gpu198 未确认指纹时 `target status` 退 18 且未在远端执行任何命令。证据：`tests/test_remote.py` 的 6 个指纹用例 + ADR-0009 |

| 派发全链路（真实远端机，已达成，2026-11-06） | gpu198（他人长训占着 GPU，全程只读 + 假引擎，不碰 CUDA）：`target test lab198` 首次退 18 展示 `SHA256:<redacted>`（与本机既有 `~/.ssh/known_hosts` 交叉验证逐字一致），加 `--accept-new-host-key` 后连通；改 known_hosts 公钥后退 18 并同时打出两个指纹。用不加载 torch 的假引擎（经 PATH_PREFIX 指向隔离目录 `~/.ftflow/fake-bin/`，测完已删）跑通 `train demo --target lab198`：退出码 0、14 秒、任务表 KIND `train.remote`、LOSS 0.4200、本地与远端 adapter 的 sha256 一致（f38804da…a8c67）、远端 `~/.ftflow/runs/<job-id>/` 同构；派发前后 GPU 占用不变（9033 MiB），`nvidia-smi` 进程列表里没有本任务 |
| GPU 回退（已达成，2026-11-06） | 目标机缺 `nvidia-cdi-hook` 时平台退回显式设备绑定：设备节点 `--device` + 宿主驱动库只读挂。实测容器里 `cuInit` 返回 0、`cuDeviceGetCount` 看到 1 个设备，整条远端容器链路在 `gpu: all` 下跑通（产物 sha256 与远端一致）。同日查清 CDI 不可用的真因并修好：**不是缺 hook，是 podman 5.7 默认不搜 `~/.cdi`**（那台机的 toolkit 是手工解包在 `~/.local/lib/nvidia-ctk/`，规格在 `~/.cdi/nvidia.yaml`）。平台改为一律带 `--cdi-spec-dir=<远端 home>/.cdi`（探针与容器命令都带），实测把系统级规格挪走后平台照样走 CDI。期间补装的 nvidia-container-toolkit 1.20.1-1（只新增 4 个包、0 升级 0 卸载，驱动 `nvidia-driver-615-open` 未动，别人的训练未受影响）只是让默认路径也能搜到规格，属治标。证据：`tests/test_remote.py` 4 个用例 + ADR-0012 |
| 代码漂移（已达成，2026-11-06） | 远端 agent 停在旧代码时 `deploy` 从 `unchanged` 变成 `started`（按代码指纹重启升级）；派发前指纹不一致则拒派退 18 并指路 `deploy`，不再把协议错配报成「输出不是 JSON」。单元归谁管改问 systemd 本人：登记里没写 unit 也不再把 systemd 管的 agent 降级成 nohup。证据：`tests/test_remote.py` 4 个用例 + `tests/test_dispatch.py` 1 个用例 + ADR-0010 |

| 远端容器（已达成，2026-11-06） | gpu198（他人长训占 GPU，全程不碰 CUDA）：镜像在目标机上构建（控制面 scp 构建上下文 → 远端 `podman build`）→ digest 钉在 Spec 的 `runtime.image_digest` → 派发前核对 → 容器起 → 引擎在容器里跑 → 产物回传，sha256 与远端一致（f38804da…a8c67）；`ftflow status` 的 LOSS 0.3700（容器里的引擎输出）；容器日志里的配方路径是 `/work/experiments/exp-002/recipe.yaml`（容器内相对路径，G3）；派发前后 GPU 占用不变（9033 MiB），`nvidia-smi` 进程列表里没有本任务。GPU 映射不通时（目标机缺 `nvidia-cdi-hook`，只装驱动没装 toolkit）派发前就退 10 并说清原因，不静悄悄退回 CPU。证据：`tests/test_remote.py` 8 个用例 + `tests/test_dispatch.py` 1 个用例 + ADR-0011 |

| 远端真实训练（已达成，2026-11-06） | gpu198（他人长训占着 GPU，全程 CPU 训练，不碰 CUDA）：训练镜像在目标机上构建（控制面 scp `docker/` 上下文 → 远端 `podman build`，python:3.12-slim + torch 2.15.0 CPU 轮子 + LLaMA-Factory 0.9.5 + modelscope 1.40.2），digest `sha256:bfe18a3c…` 钉进 Spec 的 `runtime.image_digest`，派发前核对；`ftflow train demo --target lab198` 退出码 0，任务 `job-20261106-035830-9c36`、KIND `train.remote`、STATUS `succeeded`、STEP 10、LOSS 1.4280；真 loss 曲线 3.367 → 1.428（train_loss 2.2、train_runtime 362.8 s、4,399,104 个可训练参数）；产物回传到 `artifacts/adapters/exp-002/`（adapter_model.safetensors 17.6 MB + checkpoint-10 + train_results.json），本地与远端 sha256 一致（dd4ec29b…）；模型缓存落远端 `~/.ftflow/cache/modelscope`（954 MB，跨任务复用）；派发前后 `nvidia-smi` 显存占用不变（8993 MiB / 100%，别人的任务），compute-apps 里没有本任务。踩坑：podman 不建不存在的挂载源，缓存目录不先建就退 125（平台已在派发前 `mkdir -p`）。证据：`tests/test_remote.py` + `tests/test_container.py` + `tests/test_dispatch.py` + ADR-0013 |

## 用户故事（原文）

#### US-REMOTE-001 注册远程目标（P1）

**作为** 平台工程师，**我想** 把 GPU 机器注册成执行目标，**以便** 本机生成、远端训练。

- Given `ftflow target add gpu-01 --ssh user@host --gpu 1`，When `ftflow target list`，Then 显示目标、连通性、GPU 型号与显存。
- Given 目标不可达，When 添加，Then 保存但标 `unreachable`，退出码 13 仅在 `--check` 时返回。

#### US-REMOTE-002 远程派发与回传（P1）

**作为** 平台工程师，**我想** 一条命令把 run 派到远端并拿回产物，**以便** 不用手动 rsync。

- Given 已注册 gpu-01，When `ftflow run cs-bot --target gpu-01`，Then 在远端建同构目录、同步代码与数据版本、启动、心跳回传。
- Given 远端断连，When 超过 60 秒无心跳，Then 标 `lost`，本机保留最后日志，不重复启动。

#### US-DEPLOY-001 连接远程目标（P0）

**作为** 平台工程师，**我想** 用一把 key 把 GPU 机器接进来，**以便** 本机生成、远端训练。

- Given 主机与 SSH key，When `ftflow target add gpu-01 --ssh user@10.0.0.5 --jump bastion`，Then 首次连接展示主机指纹要求确认，通过后指纹写进 `targets/gpu-01.yaml`。
- Given 用密码登录，When 加 `--password-stdin`，Then 密码只进系统 keyring，不落盘、不进日志、不回显。
- Given 配了 ProxyJump，When `target test gpu-01`，Then 经跳板机连通并显示端到端延迟。
- Given 主机指纹变了，When 再连，Then 拒绝，提示 `--accept-new-host-key`，退出码 18。

#### US-DEPLOY-002 安装远端 agent（P0）

**作为** 平台工程师，**我想** 一条命令把 agent 装好并自启，**以便** 不用手工配 systemd。

- Given 可达的 Linux 主机，When `ftflow deploy gpu-01`，Then 预检 OS/架构/磁盘/GPU/容器运行时，把 `ftflow-agent` 装到 `~/.ftflow/agent/`，起 `systemd --user` 单元（无 systemd 回退 nohup + pid 文件）。
- Given 需要 sudo，Then 只允许白名单命令（装 podman、加载 CDI、写 systemd 单元），逐条展示并记录。
- Given agent 起来，When 控制面经 SSH 隧道探活，Then 返回版本、GPU、磁盘、镜像缓存，`targets/gpu-01.yaml` 标 ready。
- Given 远端已有旧版 agent，When deploy，Then 版本握手后升级，旧进程保留到新进程就绪。

#### US-DEPLOY-003 远程派发与回收（P0）

**作为** 平台工程师，**我想** 一条命令派到远端并自动拿回产物，**以便** 不手写 rsync。

- Given ready 的目标，When `ftflow run cs-bot --target gpu-01 --detach`，Then agent 校验并拉镜像、起容器、回传心跳与日志；本机关机 10 分钟后重连，任务仍在跑。
- Given 训练结束，When 回传，Then 按 manifest 拉 checkpoint / adapter / 日志并校验 sha256；缺失重传，不覆盖已有产物。
- Given 本机断网，When agent 检测心跳中断，Then 任务继续，事件本地排队；重连后补发，状态不丢。

#### US-DEPLOY-004 远端故障与回收（P0）

**作为** 平台工程师，**我想** 远端重启后能自动归位，**以便** 不用人工对账。

- Given 远端重启，When 控制面重连，Then agent 自启并扫描容器：已退出标终态，仍在跑则重新挂心跳。
- Given agent 失联 > 5 分钟，When 派发新任务，Then 拒绝并标 `degraded`，退出码 13。
- Given 任务取消，When `ftflow stop`，Then agent 先 SIGTERM 容器，超时再 kill，产物尽量回收。

## 风险

- 远端环境差异 → deploy 分层预检 + 最小系统矩阵。
