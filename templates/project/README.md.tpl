# {{NAME}}

由 ftflow {{VERSION}} 生成的训练工程。目标：{{GOAL}}

## 三条命令

```bash
pip install -r requirements.txt
python build_data.py
bash launch.sh --dry-run
```

`launch.sh` 不带 `--dry-run` 时会调用 `llamafactory-cli train recipes/llamafactory_sft.yaml`，需要 GPU 环境与 LLaMA-Factory；本机没有时可以只跑到 `--dry-run`。

## 目录

```text
project.yaml          工程清单（data / model / training / evaluation / serve / agent）
build_data.py         数据管线：inspect → normalize → dedupe → quality_filter → split
launch.sh             数据构建 + 训练启动
recipes/              LLaMA-Factory 配方（由 Spec 生成）
pipelines/            管线定义（由 Spec 生成）
datasets/source/      原始数据（不入库）
datasets/validated/   构建后的 train/valid/test（不入库）
artifacts/            权重、adapter、导出（不入库）
reports/              data_quality.json 等报告
experiments/          每次运行的产物
```

## 改配置

改 `project.yaml` 后重跑 `python build_data.py`；配方由 `ftflow` 重新生成时覆盖，不手改。
训练超参在 `training.hyperparameters`，引擎私有参数放 `training.backend_options`。

## 独立运行契约（G1–G5）

- 不 `import ftflow`；只依赖本仓库文件与 `requirements.txt`。
- 所有路径相对工程根，任意目录执行 `bash launch.sh` 都能跑。
- 引擎与依赖版本钉死；训练段版本在 M2 接入实测后写入。
- 移走平台目录后仍可运行；`ftflow verify --standalone` 验收（M1 末落地）。
