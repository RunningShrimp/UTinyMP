# 数据段运行镜像：只装生成物需要的依赖，训练依赖由训练镜像单独维护。
FROM docker.io/library/python:3.12-slim

RUN pip install --no-cache-dir pyyaml==6.0.2

WORKDIR /work
