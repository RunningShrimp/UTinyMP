# 远端真实数据全流程运行记录（2026-11-16）

Qwen2.5-0.5B-Instruct + alpaca-gpt4-data-zh 真实数据，远端 CPU 容器训练 →
本地评测/审计/推理。目标机 gpu198（远端训练机别名），容器 `ftflow-train:0.1`，
`gpu: none`（ADR-0013 口径）。工作区 `~/ftflow-remote-test/`。

## 1 数据与工程

```bash
# 拉真实数据（ModelScope 数据集，31.8 MB）
MODELSCOPE_CACHE=<ws>/cache/modelscope <train-venv>/bin/python -I -c "
from modelscope import snapshot_download
print(snapshot_download('AI-ModelScope/alpaca-gpt4-data-zh', repo_type='dataset'))"

# 转换：过滤（instruction≥8 字、output≥4 字）→ 去重 → 固定种子抽样 300
# 脚本：<ws>/scripts/prep_alpaca_zh.py；47092 条有效池 → 300 条
<train-venv>/bin/python -I scripts/prep_alpaca_zh.py <src>/train.csv raw_alpaca_zh_300.jsonl 300

# 建工程（--data 自动出画像）→ 数据管线
ftflow new zh-sft --goal "中文指令跟随微调" --data raw_alpaca_zh_300.jsonl
ftflow run zh-sft                      # v001：271 训练 / 15 验证 / 14 测试
```

Spec 要点：`method: lora`（CPU 容器跑不了 bitsandbytes）· `backend_options:
{max_steps: 50, cutoff_len: 256}` · `runtime: {mode: container, image:
ftflow-train:0.1, gpu: none}`。改完 `rm recipes/llamafactory_sft.yaml &&
ftflow regenerate zh-sft && ftflow validate zh-sft`。

## 2 派发与回收

```bash
ftflow train zh-sft --target gpu198    # 同步 → 远端容器 → 回收（sha256 校验）
```

实测（exp-003 / job-20261116-155804-7b2c）：succeeded，exit=0，任务全程
254.9 s（训练本体 241.4 s，50 步 ~4.8 s/step）；train_loss 8.0 → 1.637（末步
1.384）；adapter 回传后本地/远端 sha256 一致（bcb6368d…）。

## 3 回收后的本地环节

```bash
FTFLOW_PYTHON=<train-venv>/bin/python ftflow eval zh-sft      # 自动解析 exp-003
ftflow audit zh-sft                                           # 重叠 0 处
ftflow report zh-sft                                          # report.md 36 行
FTFLOW_PYTHON=<train-venv>/bin/python ftflow serve zh-sft --port 8125 --detach
```

实测：eval exit 0（base loss 1.9307/PPL 6.89 → tuned 1.8173/PPL 6.16）；
audit exit 0（重叠 0）；serve `/health` 返回 `adapter_path=exp-003`，chat
回复连贯中文。

## 4 已知边界与诚实结论

- char_f1 0.343 → 0.300 **微降**：通用指令数据上字符袋 F1 对金句式答案不敏感，
  loss/PPL 下降才是有效信号；窄域数据（如客服）上该指标才有区分度。
- 0.5B 模型 + 300 样本 + 50 步只证明「链路与指标通路」，不证明效果达标；
  效果结论要等 GPU 真训练与正式评测集（§1.3 在挂项）。
- CPU 容器 ~4.8 s/step（cutoff 256，batch 1，accum 8）：50 步约 4 分钟，
  更大数据量需 GPU（训练机 4070 Ti 卡空后按 remote-gpu-setup.md 配 CDI）。
- 本轮实测抓出并修复的回归：reap 曾把远端任务当本地任务误标 failed/9
  （commit bc7164e，含回归测试）；serve/eval 生成物自动解析 exp-NNN
  （commit fb9ed2d）。

## 5 GPU 容器训练（2026-11-16 卡空后补测）

目标机 RTX 4070 Ti 12G（驱动 615.71.09 / CUDA UMD 13.4），CDI 规格
`~/.cdi/nvidia.yaml`。Spec 只改三处：`image: ftflow-train-gpu:0.1`、
`gpu: all`、步数不变。

```bash
ftflow target deploy gpu198    # 改平台代码后先升级 agent（指纹不符退 18 时）
ftflow train zh-sft --target gpu198
```

实测（exp-007 / job-20261116-232741-4f41，与 CPU 50 步同数据同参）：

| 指标 | CPU 容器 | GPU 容器 |
| --- | --- | --- |
| 步速 | 4.8 s/step（0.208 步/s） | **0.633 s/step（1.58 步/s，7.6×）** |
| train_loss（50 步） | 1.6371 | **1.6367**（跨设备一致性） |
| adapter sha256 | bcb6368d… | 4fea5eec…（本地/远端一致） |
| 显存 | n/a | **整卡峰值 2835 MiB**（含 221 基线，util 33-46%） |

镜像打法：slim 基座 + PyPI 默认 torch 2.15.0（打包 CUDA 13 用户态库，
依赖 nvidia-*-cu13），宿主驱动 ≥13 即可，不需要 CUDA 基础镜像；内核态
经 CDI 由宿主驱动提供。日志确认 `device: cuda:0`。

已知缺口（已修）：远端容器训练不产 vram.json——`vram.sampler` 只挂本地
执行路径。已修（2026-11-17，bd02868 + a003864）：agent 起采样线程，按
**文件路径**加载 core/vram.py（包级 import 会经 `core/__init__` 拉
pydantic，远端没有——真机部署当场抓出）；峰值与采样序列随产物清单回传。
实测：exp-008 回传 `vram.json` 峰值 2835 MiB，与外部 nvidia-smi 采样
分毫不差；`ftflow status` 的 VRAM 列从此有值。

