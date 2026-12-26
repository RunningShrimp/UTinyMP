# GPU 训练镜像：与 ftflow-train 同构，torch 换 CUDA 版（§1.3 容器内训练 GPU）。
# 数据段镜像（ftflow-runtime.Dockerfile）只跑数据管线；CPU 训练用 ftflow-train。
FROM docker.io/library/python:3.12-slim

# PyPI 默认 torch 就是 CUDA 版（2.15.0 打包 CUDA 13 用户态库，依赖 nvidia-*-cu13）：
# 宿主驱动 ≥ CUDA 13 即可（目标机 615.71.09 / CUDA UMD 13.4 实测），容器内
# 不需要 CUDA 基础镜像；内核态由宿主驱动经 CDI 提供（ADR-0011/0012）。
RUN pip install --no-cache-dir torch==2.15.0 torchvision torchaudio torchdata

# 版本由 LLaMA-Factory 自己钉（transformers<=5.6.0、accelerate<=1.11.0 等），
# 与 CPU 镜像同版本；换引擎版本要重跑冒烟。
RUN pip install --no-cache-dir llamafactory==0.9.5 modelscope==1.40.2

# GPU 训练依赖：bitsandbytes（QLoRA 4-bit）与加速内核。
# 注意：python:3.12-slim 缺少 nvcc/g++/ninja 与 CUDA 头文件；若目标机 PyPI
# 无匹配 Python 3.12 + PyTorch 2.15 + CUDA 13 的预编译 wheel（尤其 flash-attn），
# 请改用经 SHA-256 校验的预编译 wheel、多阶段 nvcc/g++/ninja 构建镜像，或回退
# PyTorch 默认 sdpa，避免 Docker 构建无预期硬失败。
RUN pip install --no-cache-dir bitsandbytes==0.51.0 liger-kernel==0.8.6 \
    && pip install --no-cache-dir --no-build-isolation flash-attn==2.8.3

ENV TOKENIZERS_PARALLELISM=false \
    WANDB_DISABLED=true

WORKDIR /work
