# 目标机 GPU 环境准备（远端容器训练）

远端容器要拿 GPU，两条路：CDI（首选）或显式设备绑定（平台自动回退）。
CDI 需要目标机上装 **nvidia-container-toolkit**；缺了它平台会退回显式绑定
（实测也能拿到 GPU，见 ADR-0012），但 CDI 更稳，建议装上。

## 先判断目标机有没有能用的 GPU

```bash
ssh <user>@<host> 'nvidia-smi --query-gpu=name,memory.used --format=csv; ls /dev/kfd 2>&1'
```

- 有 `nvidia-smi` → NVIDIA 卡，按下面装 toolkit
- 只有 `/dev/kfd`（AMD）→ **先看下面那节**：核显多半跑不了 ROCm 训练
- 两者都没有 → 只能走 CPU 路径（`runtime.gpu: none`）

## AMD 核显：多数情况下用不了

桌面 Ryzen 的核显（gfx1036/gfx1038）**没有 ROCm 的矩阵乘内核**：rocBLAS 的
Tensile 库里从来没编过这几档 ISA，实测矩阵乘报
`hipErrorNotFound: named symbol not found`；用 `HSA_OVERRIDE_GFX_VERSION=10.3.0`
冒充 gfx1030 也不行（上游缺口，不是裁剪问题）。加法类算子能跑，
但训练的主体是矩阵乘——等于没有 GPU。

所以**核显空闲 ≠ 能训练**。要 AMD 真跑训练得从源码构建带 gfx1036 的 ROCm
（数小时到数天、占满磁盘），本平台不走这条路。没有 NVIDIA 卡时，
远端训练走 CPU（`runtime.gpu: none`，见 ADR-0013）。

## 判断目标机缺不缺 toolkit

```bash
ssh <user>@<host> 'command -v nvidia-cdi-hook; ls /usr/lib/*/libcuda.so.1 2>/dev/null'
```

- `nvidia-cdi-hook` 有输出 → CDI 可用，平台直接走 CDI
- 没有输出 → 缺 toolkit，按下面装

## 安装（要 sudo）

目标机上的驱动版本要与 toolkit 匹配；`nvidia-ctk cdi generate` 会按当时的驱动
生成规格，所以顺序是「装 toolkit → 生成规格」。

**先看有没有现成的源**：目标机已经配了 CUDA 源（`/etc/apt/sources.list.d/cuda-*.list`）
就不用再加 NVIDIA 容器仓库。

**先确认「CDI 为什么不通」**：2026-11-06 在 gpu198 上查出的真因不是缺
hook，而是 **podman 5.7 默认不搜用户家目录**——那台机的 toolkit 是手工解包在
`~/.local/lib/nvidia-ctk/`（不在 dpkg 里），规格在 `~/.cdi/nvidia.yaml`，
不显式 `--cdi-spec-dir` 就是「unresolvable CDI devices」。平台现在一律带
`--cdi-spec-dir=<远端 home>/.cdi`，**这种情况下不需要装任何包**：

```bash
ssh <user>@<host> 'podman run --rm --cdi-spec-dir=$HOME/.cdi \
  --device nvidia.com/gpu=all docker.io/library/python:3.12-slim echo CDI-OK'
```

```bash
# 0) 目标机已有 CUDA 源就直接跳到第 2 步
apt-cache policy nvidia-container-toolkit | head -3

# 1) 没有源才加 NVIDIA 容器仓库
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# 2) 先看会动什么（别跳过：确认不会升级驱动）
sudo apt-get update
sudo apt-get install -s nvidia-container-toolkit

# 3) 装（不装推荐包，避免顺带升级别的东西）
sudo apt-get install -y --no-install-recommends nvidia-container-toolkit

# 4) 生成 CDI 规格（写到用户目录，不用 sudo）
nvidia-ctk cdi generate --output=$HOME/.cdi/nvidia.yaml
```

**不要**跑 `nvidia-ctk runtime configure --runtime=podman`：那会把 podman 的默认
运行时改成 nvidia，影响这台机器上**所有**容器的启动方式。CDI 不需要它。

## 验证

```bash
ssh <user>@<host> 'podman run --rm --device nvidia.com/gpu=all \
  docker.io/library/python:3.12-slim echo CDI-OK'
```

打印 `CDI-OK` 就说明 CDI 通了。之后平台的远端容器派发会自动优先用 CDI
（先试 CDI，不通才退回显式绑定）。

2026-11-06 实测（gpu198）：装完 toolkit 后 `~/.cdi/nvidia.yaml`
（2026-11-01 就在，规格没变）直接可用——之前不可用的原因就是缺
`nvidia-cdi-hook` 这个二进制，规格本身是对的。平台侧 `gpu_plan` 随之
自动改走 CDI：`['--device', 'nvidia.com/gpu=all']`。

## 平台侧怎么用

工程的 `project.yaml` 里写：

```yaml
runtime:
  mode: container
  image: <目标机上已有的镜像>
  image_digest: <该镜像的 digest>
  gpu: all
```

镜像在目标机上构建（控制面与目标机架构不同，搬不过去）；digest 钉在 Spec 里，
派发前核对，对不上退 18。详见 ADR-0011。

没有可用 GPU 时改成 `gpu: none`：容器在远端 CPU 上真训练，链路一样通
（ADR-0013）。

## 训练镜像还得有引擎

平台镜像只是数据段镜像（python + pyyaml），**没有 LLaMA-Factory**。真训练要用
另建的训练镜像（AGENTS §1.3）。
