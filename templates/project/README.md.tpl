# {{NAME}}

由 ftflow {{VERSION}} 生成的训练工程。目标：{{GOAL}}

## 三条命令

```bash
pip install -r requirements.txt
python build_data.py
bash launch.sh --dry-run
```

Windows / 跨平台：

```bash
python launch.py --dry-run
```

第三条是**干跑**：它只打印将要执行的训练命令，不会训练任何模型。
真正的训练需要 LLaMA-Factory 与 GPU（本机没有时先只跑 `--dry-run` 验链路）。
`launch.sh` / `launch.py` 不带 `--dry-run` 时会调用 `train/train.py`，由它转交 `llamafactory-cli` 启动训练。

## 目录

```text
project.yaml          工程清单（data / model / training / evaluation / serve）
ftflow.lock           生成器版本、模板 hash、引擎版本、镜像引用（运行时不读）
build_data.py         数据管线：inspect → normalize → dedupe → quality_filter → split
train/train.py        薄封装：拼引擎 CLI、起子进程、转发日志（无训练循环）
train/recipe.yaml     本次训练的 LLaMA-Factory 配方
recipes/              可复用配方（与 train/recipe.yaml 同源，sweep/评测按此路径取）
launch.sh             数据构建 + 训练启动（POSIX）
launch.py             数据构建 + 训练启动（跨平台 / Windows）
pipelines/            管线定义（由 Spec 生成）
datasets/source/      原始数据（不入库）
datasets/validated/   构建后的 train/valid/test（不入库）
artifacts/            权重、adapter、导出（不入库）
reports/              data_quality.json 等报告
experiments/          每次运行的产物
```

## 改配置

改 `project.yaml` 后重跑 `python build_data.py`；配方再生成只出 diff / 写 `<file>.ftflow-new`，手改不会被静默覆盖；用 `ftflow regenerate` 查看并裁决。
训练超参在 `training.hyperparameters`，引擎私有参数放 `training.backend_options`。

## 独立运行契约（G1–G5）

- 不 `import ftflow`；只依赖本仓库文件与 `requirements.txt`。
- 所有路径相对工程根，任意目录执行 `bash launch.sh` 都能跑。
- 依赖按段钉死版本，`ftflow.lock` 记录生成器版本与模板 hash。
- 移走平台目录后仍可运行；`ftflow verify --standalone` 验收。
