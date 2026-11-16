# 本机 MPS 冒烟：10 步 LoRA

目的：验证「Spec → 生成物 → LLaMA-Factory」这条链在本机能跑通，产出 adapter 文件即可，**不产出可用权重**。显存、吞吐、收敛结论一律到 Linux + NVIDIA 训练机复核。

## 1 训练环境（仓库内，独立于平台 venv）

```bash
cd <repo>
export UV_CACHE_DIR=$PWD/.cache/uv
uv venv .cache/train-venv --python 3.12
uv pip install --python .cache/train-venv/bin/python torch transformers accelerate peft datasets modelscope
uv pip install --python .cache/train-venv/bin/python llamafactory
```

实测版本：torch 2.15.0（MPS 可用）、transformers 5.6.0、LLaMA-Factory 0.9.5。

拉模型（约 1 GB，缓存在仓库内）：

```bash
MODELSCOPE_CACHE=$PWD/.cache/modelscope .cache/train-venv/bin/python -c "
from modelscope import snapshot_download
print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'))"
```

## 2 造一个工程

```bash
T=/tmp/ftflow-smoke && rm -rf $T && mkdir -p $T && cd $T
<repo>/.venv/bin/ftflow init
<repo>/.venv/bin/ftflow new cs --goal "客服售后答复微调"
cp <repo>/examples/tutorial/raw.jsonl projects/cs/datasets/source/
<repo>/.venv/bin/ftflow run cs
```

改 `projects/cs/project.yaml`：

```yaml
model:
  id: Qwen/Qwen2.5-0.5B-Instruct   # 起跑前自动解析到 .cache/modelscope 里的本地快照
training:
  steps:
    - {task: sft, method: qlora, backend: llamafactory}
  backend_options: {max_steps: 10, cutoff_len: 256}
```

模型 id 不用手写绝对路径：起跑前平台会在 ModelScope/HF 缓存里找这份模型，
找到就把快照路径写进 `experiments/exp-NNN/recipe.yaml`，命令凭证 `cmd.json` 的 `model` 段也记着它。
没找到就保留 id 交给引擎自己下载。

配方是生成物，改 Spec 后要重新生成；已存在的文件不会自动覆盖：

```bash
rm projects/cs/recipes/llamafactory_sft.yaml
<repo>/.venv/bin/ftflow regenerate cs
```

## 3 跑训练

```bash
FTFLOW_LLAMAFACTORY=<repo>/.cache/train-venv/bin/llamafactory-cli \
MODELSCOPE_CACHE=<repo>/.cache/modelscope HF_HOME=<repo>/.cache/hf WANDB_DISABLED=true \
<repo>/.venv/bin/ftflow train cs --method lora
```

`--method lora` 是给 macOS 用的：默认的 qlora 需要 bitsandbytes，macOS 没有 CUDA 轮子，
起跑前预检就会退 10 并提示 `--method lora`（不用等引擎跑到量化那步才报错）。
这个开关只改这次运行的配方副本，不动 `project.yaml`。

实测：退出码 0，10 步耗时 15.4 s，loss 2.745 → 1.427，`train_loss` 2.199；产物在 ~~`projects/cs/artifacts/adapters/`~~ → `projects/cs/artifacts/adapters/exp-NNN/`（2026-11-15，原因：训练产物按实验 ID 分目录，AGENTS §6.7 #3 / `runner.adapter_dir`）。新布局已复跑（2026-11-16，全流程实测）：退出码 0，训练本体 17.4 s（任务全程 27.9 s），`train_loss` 1.4567、末步 loss 0.391，`adapter_model.safetensors`、`checkpoint-10`、`train_results.json` 都在 exp 目录下。

## 4 评测基座与 adapter

```bash
FTFLOW_PYTHON=<repo>/.cache/train-venv/bin/python HF_HOME=<repo>/.cache/hf \
<repo>/.venv/bin/ftflow eval cs
cat projects/cs/reports/evaluation.json
```

实测（1 行测试集）：退出码 0；base loss 3.5021 / PPL 33.19 / char_f1 0.209，finetuned loss 1.4733 / PPL 4.36 / char_f1 0.267，delta loss -2.03 / f1 +0.058。只证明链路通，不证明效果——1 行样本说明不了泛化，达标线要等 M3 的评测集与基线。~~`ftflow eval cs` 默认可用、无需指定 adapter~~ → 新布局下默认 adapter 由 `runner.newest_adapter` 解析（见 `docs/design/agent-workflow/smoke-m1.md` 修复 bug 1）。新布局已复跑（2026-11-16，18 行训练 / 1 行测试）：`ftflow eval cs` 退出码 0，自动解析 `artifacts/adapters/exp-002`；base loss 3.5021 / f1 0.209，finetuned loss 0.369 / f1 0.737；`python eval.py` 独立运行（不带 `--adapter`）同样自动解析（eval.py 模板自带 `newest_adapter`）。

`FTFLOW_PYTHON` 必须指向装了 torch/transformers/peft 的解释器；默认用平台 venv，那里没有这些包。

评测前会先跑训练/测试集重叠审计（exact 或字符 8-gram Jaccard ≥ 0.8），有重叠直接退出 11；单独跑：

```bash
<repo>/.venv/bin/ftflow audit cs      # 写 reports/leakage.json
<repo>/.venv/bin/ftflow report cs     # 写 reports/report.md（28 行，含结论/指标/失败样例）
```

## 5 推理服务

```bash
FTFLOW_PYTHON=<repo>/.cache/train-venv/bin/python HF_HOME=<repo>/.cache/hf \
<repo>/.venv/bin/ftflow serve cs --port 8123 --detach
curl -fsS http://127.0.0.1:8123/health
curl -fsS -X POST http://127.0.0.1:8123/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"订单 1003 什么时候到？"}],"max_tokens":40}'
pkill -f "serve/app.py --port 8123"
```

实测：`/health` 返回 `{"status":"ok","adapter":true,"device":"mps",...}`；chat 返回 `choices[0].message.content` 与 `usage`（39 prompt / 24 completion）。服务是独立进程，不 import ftflow；显存不足时打印 `OOM_SERVE` 退出 9。serve 依赖 fastapi/uvicorn，已在 `requirements.txt` 钉版本。~~该 `adapter: true` 为旧布局实测~~ → 新布局下生成的 `serve/app.py` 仍写死 `ADAPTER = artifacts/adapters`，默认加载预计失败（见 `smoke-m1.md` 发现 1）。已修复并复跑（2026-11-16）：serve 模板自动解析 `exp-NNN`（`resolve_adapter`/`newest_adapter`，与平台 `runner.newest_adapter` 同口径），`/health` 返回 `adapter:true` 与 `adapter_path:"artifacts/adapters/exp-002"`，chat 回复切题（订单 1003 物流领域）。

## 6 sweep（换模型/配方跑多组）

```bash
export FTFLOW_LLAMAFACTORY=<repo>/.cache/train-venv/bin/llamafactory-cli
M=<repo>/.cache/modelscope/models/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master
<repo>/.venv/bin/ftflow sweep cs --models "$M" --recipes llamafactory_sft
<repo>/.venv/bin/ftflow sweep cs --report <key>
```

实测：`exp-001` 31.5 s、`succeeded`、train_loss 2.199；同一命令重跑输出「跳过（已完成）」。每组产出一个 `experiments/sweeps/<key>/exp-<NNN>/`（`recipe.yaml`、`cmd.json`、`summary.json`、`train.log`、`result.json`、`adapter/`），汇总与对比表在 `experiments/sweeps/<key>/`。组合键是 models+recipes 的 sha256 前 8 位，换参数就是新一次 sweep。

每个组合在任务库里有一条任务（KIND `train.sweep.llamafactory`）：`ftflow status` 看得到，`ftflow logs <job-id>` 读得到该组的 `train.log`。sweep 的组合不单独 retry——重跑同一条 sweep 命令即可，已成功的组合会跳过、只补没跑完的。

sweep 的执行纪律：整轮持有工程锁与 GPU 锁（同工程并发退 17）；模型 id 先解析成本地快照，解析不到就保留 id 交给引擎下载；每组训练前做方法预检——这个方式在当前环境跑不起来（qlora 缺 bitsandbytes）时该组记为失败并写明原因，全组都没过预检时命令退 10。

## 7 边界

- qlora 需要 bitsandbytes，macOS 无轮子；本机用 `--method lora`（只改这次运行）或把 Spec 的 method 改成 lora。
- 方法预检只看得到宿主上的引擎环境：容器模式（`runtime.mode: container`）看不到镜像里的依赖，不做这项检查。
- MPS 不支持 `pin_memory`，日志里会有一条 warning，属预期。
- 训练在宿主上跑是「冒烟」，正式训练必须走容器（AGENTS R11）。
- 训练日志在 workspace 的 `state/logs/job-*.log`，用 `ftflow logs <job-id>` 看。
- 显存采样靠 `nvidia-smi`：macOS 没有，status 的 `VRAM(MiB)` 列留空、sweep 报告标 `n/a`（查不到不猜）；训练机上才有真值。
- 显存是**整卡口径**：目标机实测整卡 9037 MiB，而训练进程自身占 8134 MiB，差的 425 MiB 是同机的桌面程序——卡上还有别的进程时读数会偏高，独占的机器上偏差接近 0。
