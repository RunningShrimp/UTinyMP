# 数据段运行镜像：只装生成物需要的依赖，训练依赖由训练镜像单独维护。
FROM docker.io/library/python:3.12-slim

# 运行期由控制面按 --userns=keep-id（Podman）或 --user uid:gid（Docker）非 root 启动。
# 版本与 uv.lock 及 templates/project/requirements.txt.tpl 对齐。
RUN pip install --no-cache-dir pyyaml==6.0.3

WORKDIR /work
