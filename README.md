# ftflow

Agent-native 的微调工程生成与执行平台：输入目标与数据，生成可独立运行的训练工程，并负责执行、托管、远程、蒸馏与对比。

- 产品定义：[docs/spec/modules/README.md](docs/spec/modules/README.md)（模块索引）；全量基线 `docs/spec/prd-v0.2.md`
- 工程规则：[AGENTS.md](AGENTS.md)

## 现在能跑什么（M0）

```bash
uv sync
uv run ftflow init
uv run ftflow new demo --goal "客服问答，中文"
uv run ftflow validate demo
uv run ftflow list --json
```

命令一览：`init`（建 workspace）、`new`（生成工程骨架）、`list`、`validate`。全部命令支持 `--json`，输出 `{ok, code, message, hint, data}`；退出码 0 成功、2 配置或校验错误。

## 开发

```bash
uv run ruff check .
uv run mypy
uv run pytest -q
```

沙箱内 `~/.cache/uv` 与 `~/.local/share/uv` 不可写，需要：

```bash
export UV_CACHE_DIR=.cache/uv
export UV_PYTHON_INSTALL_DIR=$PWD/.cache/uv-python
```

## 目录

```text
src/ftflow/{cli,core}   M0 已落地
tests/                  16 个用例
templates/project/      工程骨架模板
docs/                   产品与工程文档
```
