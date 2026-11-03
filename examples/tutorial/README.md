# 三分钟教学样例

用 20 行客服对话，走一遍「生成工程 → 跑数据管线 → 验收契约」。全部命令在本机 macOS 可跑，不需要 GPU。

## 前置

仓库根目录执行过 `uv sync`，因此有 `.venv/bin/ftflow`。

## 命令

```bash
REPO=$(pwd)
T=$(mktemp -d) && cd "$T"

"$REPO/.venv/bin/ftflow" init --name tutorial
"$REPO/.venv/bin/ftflow" new cs --goal "客服售后答复微调"
cp "$REPO/examples/tutorial/raw.jsonl" projects/cs/datasets/source/

"$REPO/.venv/bin/ftflow" run cs
"$REPO/.venv/bin/ftflow" status
"$REPO/.venv/bin/ftflow" verify cs --standalone
```

## 预期输出

- `init`：`workspace 已就绪`，新建 8 项。
- `new`：`工程已生成：projects/cs`；目录里已有 README、launch.sh、build_data.py，并做了首个 git 提交。
- `run`：`job job-… succeeded exit=0`，日志写入 `state/logs/<job>.log`。
- `status`：一行 `succeeded`，EXIT 列为 0。
- `verify`：`PASS cs（standalone）`，G1–G5 全 OK，退出码 0。

## 生成的文件

```text
projects/cs/
  build_data.py                 # 独立数据管线，不 import ftflow
  datasets/validated/           # train/valid/test.jsonl + dataset_info.json
  reports/data_quality.json     # 行数、坏行率、分片、哈希
  recipes/llamafactory_sft.yaml  # LLaMA-Factory 配方（qlora）
  launch.sh                     # 构建数据 + 训练；--dry-run 只打印
```

## 试一下破坏契约

```bash
echo "import ftflow" >> projects/cs/build_data.py
"$REPO/.venv/bin/ftflow" verify cs
```

应当输出 `FAIL cs`、`FAIL G1`，退出码 12。把多出来的那行删掉即可恢复。

## 清理

```bash
cd / && rm -rf "$T"
```
