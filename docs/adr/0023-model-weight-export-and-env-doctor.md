REQ: REQ-UX-003, REQ-UX-004

# ADR-0023 可用模型权重导出、`ftflow up` 极简闭环与 `doctor --fix` 环境自举

- 状态：草案 · 待评审（2026-12-03）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/model_export.py`（新建）、`src/ftflow/core/doctor.py`（新建）、`src/ftflow/cli/main.py`（新增 `model export`、`up`、`doctor` 子命令）、`src/ftflow/core/export.py`（帮助文案澄清，语义不变）、`src/ftflow/adapters/llamafactory.py`（拼装 `llamafactory-cli export` 参数）
- 相关：ADR-0001（子进程执行）、ADR-0003（生成物契约 G1–G5）、AGENTS §2.6 R1/R4/R5/R6/R7/R12、§3.3 #3（固定版本 CLI 调用引擎）、§6.7（生成物目录契约）

## 背景

1. **「导出」语义错位，缺少可用模型交付链路**：
   - 现行 `ftflow export <name> <target>`（`src/ftflow/core/export.py`）导出的是**可独立运行的工程代码骨架**，并按 R12 显式排除 `datasets/`、`artifacts/`、`experiments/`、`reports/`。
   - 用户训练完 LoRA adapter 后，往往需要直接交付给下游推理引擎（vLLM、Ollama、LM Studio、llama.cpp）的合并权重或量化文件；当前必须手写 LLaMA-Factory export YAML 与 `llama.cpp` 转换命令，且极易误把 GB 级权重放进工程 git 仓库违反 R5/R12。
2. **CLI 常规上手链路过长**：
   - 完成一次端到端微调需按序手敲 `init → new → import → select --apply → run → audit → train → eval`（7–8 条命令），新手容易漏跑 `audit` 或忘加 `--apply`。
3. **环境排障与自举无统一入口**：
   - 本机/远端常因缺少 `llamafactory-cli`、torch 与 CUDA 版本不匹配、Podman 守护进程未启、镜像未构建或 ModelScope 缓存不可写而在起跑阶段失败；当前错误散落在各子命令中，缺少只读体检与受审批保护的一键修复入口。

## 决策

### 1. 区隔「工程骨架导出」与「可用模型导出」（`ftflow model export`）

- **既有 `ftflow export <name> <target>` 保持零破坏**：继续导出独立训练工程代码骨架（G1–G5），仅在 `--help` 与文档中明确标注「导出工程代码（不含数据与模型权重）」，与模型权重导出清晰区分。
- **新增 `ftflow model export <name>`**：
  ```text
  ftflow model export <name>
    --format merged|gguf|ollama      # 必填或默认 merged
    [--adapter exp-NNN]              # 缺省复用 newest_adapter 口径
    [--out <dir>]                    # 缺省落 artifacts/exports/exp-NNN-<format>/
    [--quant q4_k_m|q8_0|f16]        # gguf/ollama 时生效，默认 q4_k_m
    [--ollama-name <name>]           # ollama Modelfile 推荐模型名
    [--dry-run] [--json]
  ```
- **三档格式执行边界**：
  - `merged`：通过固定版本独立子进程执行 `llamafactory-cli export <export_recipe.yaml>`（AGENTS §3.3 #3，不 import 引擎内部实现；容器模式优先走已钉 `ftflow-train` 镜像），把基座模型与指定 `adapter` 合并为标准 HuggingFace safetensors 目录。
  - `gguf`：以 `merged` 目录为输入，探测本机或工具镜像内的 `convert_hf_to_gguf.py` 与 `llama-quantize` 完成量化；工具缺失时返回退出码 10（`EXIT_PREFLIGHT`）并打印精确安装/镜像构建指引，**绝不隐式联网下载未钉版本的第三方脚本或二进制**。
  - `ollama`：在 `gguf` 产物同目录生成标准 `Modelfile`（含相对 `FROM ./model-<quant>.gguf`、`TEMPLATE` 与停止词）及可复制的 `ollama create <name> -f Modelfile` 引导；不默认隐式改动本机 Ollama 仓库，仅在显式 `--register` 且探测到本机 `ollama` CLI 时执行登记。
- **强制红线护栏（R5 / R6 / R12 / §2.5）**：
  1. **防权重入 git（R5/R12）**：默认输出位于 `projects/<name>/artifacts/exports/exp-NNN-<format>/`（已在工程 `.gitignore` 与 `core/export.py` 排除列表中）。当用户显式传 `--out <path>` 时，调用 `git check-ignore` 检查：若目标落入任何 git 仓库且未被 `.gitignore` 忽略，**直接拒绝（退出码 2）**，提示改到仓库外或 `artifacts/exports/`。
  2. **资源锁与凭证（R6 / §2.5 #3）**：导出纳入 `JobStore` 托管并落 `export_manifest.json`（含 `base_model`、`adapter`、`format`、`quant`、`git_commit`、`files[].sha256` 与完整 `cmd.json`）；使用 GPU 合并时必须经 `core/locks.py` 获取工程锁与 GPU 锁，与在跑训练互斥（并发退 17）。
  3. **不可变输出（§2.3 #1）**：目标目录已存在且非空时拒绝覆盖（退出码 8），要求换目录或显式新版本号。

### 2. `ftflow up <name>`：2–3 命令极简闭环

- **目标用户流**：
  ```text
  # 第 1 步（初始化与导入）
  ftflow init && ftflow new my-task --data ./tickets.jsonl
  # 第 2 步（一键编排：选型 → 建数 → 审计 → 训练 → 可选评测）
  ftflow up my-task [--target gpu1] [--eval] [--dry-run] [--yes]
  # 第 3 步（可选：导出可用模型）
  ftflow model export my-task --format ollama
  ```
- **确定性编排规则（AGENTS §3.2 #2）**：
  - `ftflow up` 不引入新引擎逻辑，仅按顺序编排既有核心步骤：
    1. `validate`：校验 `project.yaml`，不通过即停（码 2）。
    2. `select --apply`：仅当 Spec 尚未选型（`precision is None` 且未显式锁死超参）时自动按目标硬件应用推荐；已有显式配置则跳过不覆盖手改。
    3. `data.build`：检查 `datasets/processed/` 当前版本与 `sources.lock` 哈希；若已最新则幂等跳过，否则构建新版本。
    4. `audit`：强制执行 `require_splits=True`（R2 fail-closed），重叠或缺分片立即阻断（码 11）。
    5. `train`：本机走 supervisor 容器链路，带 `--target` 走 `orchestrate.deploy`；训练启动前若命中 R4 高成本动作（如远端 GPU 首次派发）须交互确认或 `--yes`。
    6. `eval`（显式 `--eval` 时）：训练 `succeeded` 后自动触发评测并打印基座 vs 微调摘要。
  - `--dry-run` 模式逐行打印每一步「执行 / 跳过（附原因）」及**等价单步 CLI 命令**，保证可预期、可拆分调试。

### 3. `ftflow doctor` 与 `ftflow doctor --fix`（受 R4 审批门保护）

- **只读诊断（`ftflow doctor [--target <alias>] [--json]`，L1 自动）**：
  - 零副作用检查以下维度，每项输出 `{ id, ok, severity, detail, fix_cmd, auto_fixable }`：
    1. 控制面与工作区：Python 3.12+、`uv`、`git`、`ftflow.yaml` 与 `state/` 可写性。
    2. 容器与镜像：Podman/Docker 守护进程探活、`ftflow-runtime:0.1` / `ftflow-train:0.1` / `ftflow-train-gpu:0.1` 存在性与 digest。
    3. 硬件与加速器：本机 CUDA（`nvidia-smi` + `torch.cuda.is_available()`）/ Apple MPS / CPU 与可用磁盘空间。
    4. 训练与下载依赖：`llamafactory-cli` 版本匹配、`modelscope` CLI 与缓存目录可写性（`UV_CACHE_DIR` / `MODELSCOPE_CACHE`）。
    5. 远端目标（传 `--target` 时）：SSH 连通、主机指纹钉住状态（码 18 提示）、远端 agent 版本与 GPU 探测。
- **受控自举修复（`ftflow doctor --fix [--yes]`，L3 审批门保护）**：
  - **R4 审批留痕**：改动训练环境与镜像构建命中 AGENTS §2.6 R4，必须先打印完整变更计划（含目标路径、将执行的固定版本命令、预估下载体积），经人工确认（或显式 `--yes`）后方可执行，并向 `agent/audit/doctor.jsonl` 追加审计行（时间、批准方式、检查项 ID、命令、退出码）。
  - **R1 / R7 在跑保护**：若 `JobStore` 存在 `running` 状态的训练/评测任务，`--fix` 拒绝任何会触碰镜像/venv/缓存环境的修复项（退出码 17），防止干扰在跑进程。
  - **严格修复白名单**：
    - 允许自动执行：补建工作区缺失目录（`state/`、`projects/`、`.cache/`）、构建平台仓库内已钉版本 Dockerfile（`ftflow image build <name>`）、修复 workspace 内缓存目录权限。
    - 禁止自动执行（仅输出手工命令）：安装/升级宿主机 NVIDIA 驱动或 CUDA Toolkit、修改系统级 Python、覆盖全局 `~/.ssh/known_hosts`（指纹确认必须走专门的 `target test --accept-new-host-key`）。

### 被否方案

- **把 `ftflow export` 直接改造成导出模型权重**：破坏既有 G1–G5 工程交付契约与测试，且混淆「可复现训练代码（KB 级，可进 git）」与「模型权重（GB 级，严禁进 git）」两类资产。
- **让 `ftflow up` 跳过 `audit` 或静默忽略选型冲突以换取「一次跑通」**：违背 R2（fail-closed）与数据不丢底线，会把数据泄漏藏进黑盒。
- **让 `ftflow doctor --fix` 无确认自动 `pip install` 覆盖宿主机环境**：违背 R4（改训练环境须审批）、R7（不扰在跑进程）与版本钉死纪律（§2.1 #4）。

## 后果

- 明确分离「训练工程资产导出」与「推理权重资产导出」，补齐训练完成后到 Ollama / vLLM / llama.cpp 部署的最后一公里，同时用自动 `git check-ignore` 守住 R5/R12。
- `ftflow up` 将常见 CLI 入口从 7–8 条收敛至 2–3 条，同时保留完整单步命令与 `--dry-run` 透明度，不破坏专业用户工作流。
- `ftflow doctor` 成为新机首次装机、CI 预检与用户提报故障时的标准诊断报告入口。

## 验收判据（GWT）

1. **REQ-UX-003（模型导出与 R5/R12 守卫）**：Given 含 `artifacts/adapters/exp-001` 的工程，When 运行 `ftflow model export <name> --format merged`（及可选 `--format ollama`），Then 在 `artifacts/exports/exp-001-merged/` 产出合并权重与带 sha256 的 `export_manifest.json`；When 指定 `--out` 为某 git 仓库未忽略路径，Then 退出码 2 且不写入任何权重文件。
2. **REQ-UX-004（`up` 幂等与 `doctor --fix` 审批门）**：Given 新工程执行 `ftflow up <name> --dry-run`，Then 仅输出计划步骤与等价命令且无副作用；Given 存在 `running` 训练任务时执行 `ftflow doctor --fix --yes`，Then 退出码 17 不改动环境；无运行任务且用户确认后，`doctor --fix` 写 `agent/audit/doctor.jsonl` 并使复查项转绿。
