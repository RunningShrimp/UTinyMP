REQ: US-DEPLOY-003、US-DEPLOY-004

# ADR-0011 远端容器派发：镜像在目标机上构建，GPU 按远端算

- 状态：已接受（2026-11-06）
- 决策者：rs + AI 审查
- 影响范围：`adapters/container.py`、`deploy/remote.py`、`deploy/dispatch.py`、模块 09、AGENTS §1.1/§1.3
- 相关：ADR-0012（CDI 用不了时退回显式设备绑定）

## 背景

ADR-0002 定的是「容器为训练边界，GPU 用 CDI」。但远端派发一直只走宿主进程：agent 起的是 `<解释器> train/train.py`，容器这条边界在远端根本没接上。

真要在远端起容器，有三件事挡路：

1. **架构对不上**：控制面是 macOS/arm64，目标是 x86_64 Linux。本机构建的镜像搬不过去——`podman save` 也不行。所以镜像只能在目标机上构建。
2. **没有跨机 registry**：镜像到不了远端。只能把构建上下文 scp 过去，在远端 `podman build`。
3. **GPU 参数按谁算**：CDI 参数只在 Linux 上生成，而生成它的控制面是 macOS。按控制面这台算就什么都不给，远端白拿不到 GPU。

还有一条实测结论：目标机 gpu198 **只装了 NVIDIA 驱动，没装 nvidia-container-toolkit**，CDI 规格 `~/.cdi/nvidia.yaml` 在（`kind: nvidia.com/gpu`，有 `all`），但规格里的 hook 二进制 `nvidia-cdi-hook` 不在。podman `create` 认得设备名，`run` 时注入设备才报 `unresolvable CDI devices`——该机自己的训练容器用的是显式 `--device /dev/nvidia0` 绑定。

## 决策

- **镜像在目标机上构建**：控制面把构建上下文 scp 到远端 `~/.ftflow/build/<tag>/`，远端 `podman build`，然后读远端的 digest。
- **digest 跨机钉死**：Spec 的 `runtime.image_digest` 钉住镜像；派发前核对远端 digest，对不上退 18——跑的就是校验过的那个镜像，不是「看起来差不多」的那个。
- **GPU 参数按远端算**：`gpu_args` 允许调用方指明「容器跑在 Linux 主机上」，远端容器按远端算；本地容器仍按本机算。
- **GPU 映射要预检**：派发前在远端真起一个立刻退出的容器试（`podman create` 不算数，设备是 `run` 时才注入）。映射不通就退 10 并说清原因，**不许静悄悄退回 CPU 跑训练**。
- **容器挂远端运行目录**：`podman run -v <远端运行目录>:/work -w /work`，配方走容器内相对路径（契约 G3）；挂载源是绝对路径，因为任务命令由 agent 直接 exec、不走 shell，`$HOME` 不展开。

## 后果

- 远端容器链路已通（2026-11-06 在 gpu198 真机验证）：远端构建镜像 → digest 核对 → 容器起 → 引擎在容器里跑 → 产物回传，sha256 与远端一致。
- **CDI 在这台目标机上不可用**：缺 `nvidia-cdi-hook`。平台已加显式设备绑定回退（ADR-0012），实测回退能真正拿到 GPU；装上 nvidia-container-toolkit 后 CDI 就会自动接管。
- 运行镜像里仍然没有引擎（AGENTS §1.3）：平台镜像只是数据段镜像。真训练镜像要另装 LLaMA-Factory。
- 构建上下文留在远端 `~/.ftflow/build/`：下次构建会复用缓存，也留着排查现场用。
- 远端派发与容器模式是两条路：工程的 `runtime.mode` 决定，`host` 仍是薄封装 + 远端解释器。
