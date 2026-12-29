# GPU 训练镜像：与 ftflow-train 同构，torch 换 CUDA 版（§1.3 容器内训练 GPU）。
# 数据段镜像（ftflow-runtime.Dockerfile）只跑数据管线；CPU 训练用 ftflow-train。
FROM docker.io/library/python:3.12-slim

ARG TORCH_VERSION=2.15.0
ARG TORCH_INDEX_URL=""
ARG INSTALL_FLASH_ATTN=0

# 默认 PyPI torch==2.15.0 打包 CUDA 13 用户态库（宿主驱动 ≥ CUDA 13 实测）；
# 可通过 build-arg 切换受白名单约束的 cu118/cu121/cu124/cu130 index-url（ADR-0033）。
# torchvision/torchaudio/torchdata 不硬编码未核验版本，避免切换 TORCH_VERSION/index-url
# 时与 torch 失配；由同一索引源按兼容约束自动解析伴生轮子。
RUN if [ -n "$TORCH_INDEX_URL" ]; then \
        pip install --no-cache-dir --index-url "$TORCH_INDEX_URL" "torch==${TORCH_VERSION}" torchvision torchaudio torchdata; \
    else \
        pip install --no-cache-dir "torch==${TORCH_VERSION}" torchvision torchaudio torchdata; \
    fi

# 版本由 LLaMA-Factory 自己钉（transformers<=5.6.0、accelerate<=1.11.0 等），
# 与 CPU 镜像同版本；换引擎版本要重跑冒烟。
RUN pip install --no-cache-dir llamafactory==0.9.5 modelscope==1.40.2

# GPU 训练依赖：bitsandbytes（QLoRA 4-bit）与加速内核；默认走 PyTorch sdpa。
# 仅在显式开启 INSTALL_FLASH_ATTN=1 时安装预编译 flash-attn wheel（--only-binary），
# 避免 python:3.12-slim 缺少 nvcc/g++/ninja 时触发源码编译硬失败。
RUN pip install --no-cache-dir bitsandbytes==0.51.0 liger-kernel==0.8.6 \
    && if [ "$INSTALL_FLASH_ATTN" = "1" ]; then \
        pip install --no-cache-dir --no-build-isolation --only-binary=flash-attn flash-attn==2.8.3; \
    fi

# 非 root 运行约定：控制面启动容器时传 --userns=keep-id（Podman）或 --user uid:gid（Docker），
# 镜像本身不假设 root 写入权限；工程与模型缓存通过挂载点传入。
ENV TOKENIZERS_PARALLELISM=false \
    WANDB_DISABLED=true

WORKDIR /work
