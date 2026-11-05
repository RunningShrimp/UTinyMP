# 训练镜像：装 LLaMA-Factory 与引擎依赖（ADR-0013）。
# 数据段镜像（ftflow-runtime.Dockerfile）只跑数据管线，训练用这一张。
FROM docker.io/library/python:3.12-slim

# torch 走 CPU 轮子源：PyPI 默认给的是 CUDA 版，会多拉几 GB 驱动库，
# 而 CPU 训练用不上。torchvision/torchaudio/torchdata 必须同源，
# 否则会从 PyPI 拖回 CUDA 版，import 时报缺 libc10_cuda。
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      torch==2.15.0 torchvision torchaudio torchdata

# 版本由 LLaMA-Factory 自己钉（transformers<=5.6.0、accelerate<=1.11.0 等），
# 这里只钉引擎与 ModelScope：换引擎版本要重跑本地冒烟。
RUN pip install --no-cache-dir llamafactory==0.9.5 modelscope==1.40.2

ENV TOKENIZERS_PARALLELISM=false \
    WANDB_DISABLED=true

WORKDIR /work
