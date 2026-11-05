REQ: US-DEPLOY-003

# ADR-0013 真实训练镜像与远端 CPU 训练

- 状态：已接受（2026-11-06）
- 决策者：rs + AI 审查
- 影响范围：`adapters/container.py`、`deploy/remote.py`、`deploy/dispatch.py`、`core/runner.py`、`docker/ftflow-train.Dockerfile`、模块 09、AGENTS §1.1/§1.3
- 相关：ADR-0011（远端容器派发）、ADR-0012（GPU 设备绑定回退）

## 背景

数据段镜像 `ftflow-runtime:0.1` 只有 python + pyyaml——它跑数据管线，不跑训练。远端容器要真训练，就得有一张**装引擎**的镜像。

三个约束把做法定死了：

1. **镜像必须在目标机上构建**（ADR-0011）：控制面 macOS/arm64、目标机 x86_64，本机构建的镜像搬不过去。
2. **目标机连不上 huggingface.co**（实测：`curl` 超时，本机同一时刻 200）。配方里留模型 id、引擎自己下载时，得指到 ModelScope，否则模型永远拉不下来。
3. **目标机没有能用的 GPU**：AMD 核显是桌面 Ryzen 的 gfx1036，ROCm 的 Tensile/rocBLAS 没有它的矩阵乘内核（实测 `hipErrorNotFound: named symbol not found`，override 成 gfx1030 也不通——上游就没编这套核）；同机的 RTX 4070 Ti 正被别人的训练占着（8.9/12.3 GB、100% util）。

## 决策

- **镜像名即 Dockerfile 名**：`docker/<name>.Dockerfile`，`runtime.image: ftflow-train:0.1` 就用 `ftflow-train.Dockerfile`。不新增 Spec 字段——多一个字段就多一处要同步的地方（schema、前端、生成器）。
- **训练镜像装什么**：`python:3.12-slim` + `torch==2.15.0`（CPU 轮子）+ `torchvision/torchaudio/torchdata`（同源）+ `llamafactory==0.9.5` + `modelscope==1.40.2`。版本与本机冒烟环境一致（`docs/guide/local-training-smoke.md`）。
- **torch 必须走 CPU 轮子源**（`--index-url https://download.pytorch.org/whl/cpu`）：PyPI 默认给的是 CUDA 版，会多拉几 GB 驱动库；`torchvision` 等若从 PyPI 装，会把 CUDA 版 torch 拖回来，import 时报缺 `libc10_cuda`。
- **远端模型走 ModelScope**：给容器 `USE_MODELSCOPE_HUB=1`，缓存落在挂进来的目录（`MODELSCOPE_CACHE=/cache/modelscope`）。本机连得上 HF，不受影响——本地路径照旧。
- **模型缓存挂宿主目录**：`~/.ftflow/cache` → `/cache`。容器里 `$HOME` 不可写（rootless + `--userns=keep-id`），缓存只能落在挂进来的地方；跨任务复用也不用每次重下 1 GB 模型。
- **本轮用 CPU 训练**（`runtime.gpu: none`）：核显没有 GEMM 内核，NVIDIA 卡有别人的训练（R6：GPU 类动作串行，也不去干扰别人的活）。卡空之后换 CUDA 镜像 + `gpu: all` 即可，平台侧不用再改。

## 后果

- 远端容器真训练已跑通（2026-11-06，gpu198）：镜像在目标机上构建（digest `sha256:bfe18a3c…` 钉进 Spec）→ 容器起 → LLaMA-Factory 真训练 10 步 → 产物回传，本地与远端 adapter 的 sha256 一致（`dd4ec29b…`）；loss 3.367 → 1.428，`train_runtime` 362.8 s。训练全程在 CPU，GPU 占用与别人的任务前后不变。
- **踩坑两个**：podman 不会创建不存在的挂载源（挂不上的话容器直接退 125，平台已在派发前 `mkdir -p`）；容器里 `$HOME` 不可写（rootless + `--userns=keep-id`），模型缓存只能落在挂进来的目录。
- **显存与吞吐结论仍然没有**：CPU 训练说明不了 GPU 上的表现，要等训练机卡空（AGENTS §1.3）。
- 训练镜像比数据段镜像大两个数量级（CPU torch + LLaMA-Factory 的依赖树）：目标机磁盘要留出空间，构建要十几分钟。镜像 tag 钉 digest 后重建会换 digest，要同步更新 Spec。
- `USE_MODELSCOPE_HUB=1` 是**远端专属**：目标机的出口网络到 HF 不通。哪天真要 HF 源，得先给目标机配镜像站，再去掉这个环境变量。
