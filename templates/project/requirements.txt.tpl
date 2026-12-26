# 依赖按段分组，段标记格式 `# --- name ---`：ftflow verify 按段检查钉死情况（G4）。
# 版本来源：uv.lock（fastapi/uvicorn/pydantic/pyyaml）与本机实测
# （LLaMA-Factory 0.9.5 + torch 2.15.0，见 AGENTS §1.1 训练环境）。

# --- base: 数据管线 ---
# 数据构建只要 PyYAML，CPU 干净 venv 就能装。
pyyaml==6.0.3

# --- train ---
# 训练与评测段：装在训练环境（Linux + NVIDIA），本机 MPS 冒烟同理。
llamafactory==0.9.5
torch==2.15.0
transformers==5.6.0
peft==0.18.1
bitsandbytes==0.51.0; sys_platform == "linux"

# --- serve ---
# 推理服务段：serve/app.py 直接 import 这几个包。
fastapi==0.162.0
uvicorn==0.54.0
pydantic==2.14.2
