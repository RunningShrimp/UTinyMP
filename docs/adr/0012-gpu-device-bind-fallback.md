REQ: US-DEPLOY-003

# ADR-0012 CDI 用不了时退回显式设备绑定

- 状态：已接受（2026-11-06）
- 决策者：rs + AI 审查
- 影响范围：`adapters/container.py`、`deploy/remote.py`、`deploy/dispatch.py`、模块 09、AGENTS §1.3

## 背景

ADR-0002 的 Q1 裁的是「GPU 用 CDI」。但目标机 gpu198 **只装了 NVIDIA 驱动，没装 nvidia-container-toolkit**：CDI 规格 `~/.cdi/nvidia.yaml` 在（`kind: nvidia.com/gpu`，有 `all` 与 `0`），规格引用的 hook 二进制 `nvidia-cdi-hook` 却不在。

坑在时机上：`podman create --device nvidia.com/gpu=all` **能过**（只认设备名），设备注入是 `run` 时才做，所以真正报「unresolvable CDI devices」的是启动那一刻。该机自己的训练容器用的是显式 `--device /dev/nvidia0` 绑定，驱动库是容器创建时由当时的 toolkit hook 挂进去的（toolkit 后来没了，运行中的容器不受影响）。

结果是：只认 CDI 的平台在这台目标机上完全跑不了 GPU 容器，而换机器还会再踩一次。

## 决策

- **GPU 映射先试 CDI，不通就试显式绑定**：两种都不通才退 10（环境预检）。任何情况下都不许静悄悄退回 CPU 跑训练。
- **显式绑定长这样**：设备节点用 `--device`，驱动库用 `-v <宿主库>:<同名>:ro` 只读挂进去。这正是 nvidia-container-toolkit 的 hook 干的事；没装 toolkit 时平台自己补位。
- **驱动库只列常用的几个**：`libcuda.so`、`libcuda.so.1`、`libnvidia-ml.so.1`、`libnvidia-ptxjitcompiler.so.1`、`libnvidia-nvvm.so.1`、`libnvidia-gpucomp.so.1`。**不整目录挂** `/usr/lib/x86_64-linux-gnu`——那会把宿主的 glibc 盖进容器，容器直接起不来。挂的是宿主上实际存在的那些，版本天然对得上。
- **设备节点按字符设备过滤**：`ls` 会把目录标成 `名字:`，混进去 podman 会当成 `src:dst` 语法解析。用 `find -type c` 取。

## 后果

- 实测（2026-11-06，目标机）：显式绑定下容器里 `cuInit` 返回 0、`cuDeviceGetCount` 看到 1 个设备——**回退是真的能拿到 GPU**，不只是容器起得来。整条远端容器链路（构建镜像 → digest 钉死 → 起容器 → 引擎在容器里跑 → 产物回传）在 `gpu: all` 下跑通。
- 平台只保证「设备节点与驱动库挂得进去」；具体 CUDA 能不能用还看镜像里有没有 CUDA 运行时（torch 等）。平台镜像目前没有，这是另一件事（AGENTS §1.3）。
- **仍建议在目标机上装 nvidia-container-toolkit**：CDI 规格与驱动库注入本该由它维护，平台这只是补位。装完 CDI 就通，平台会自动走 CDI（先试的就是它）。
  → 2026-11-06 实测更正：~~CDI 不可用是目标机缺 `nvidia-cdi-hook`~~ → **真因是 podman 5.7 默认不搜用户家目录**：目标机其实有手工解包的 toolkit（`~/.local/lib/nvidia-ctk/`，不在 dpkg 里）与规格（`~/.cdi/nvidia.yaml`），但不显式 `--cdi-spec-dir` 就报「unresolvable CDI devices」。平台已改为一律带 `--cdi-spec-dir=<远端 home>/.cdi`（探针与容器命令都带），实测不装任何包也能走 CDI。
- **装 nvidia-container-toolkit 治标不治本**：apt 装上后 `nvidia-cdi-refresh` 会在 `/var/run/cdi/` 生成系统级规格，默认路径也能搜到——但那只是让 podman「碰巧」找到规格。平台的正解是显式指规格目录。
- 库的清单是「宿主上有的那几个」，不是一份固定列表：宿主驱动版本不同，提供的库也不同，平台按实际存在的挂。
