REQ: REQ-ADV-001, REQ-ADV-002, REQ-ADV-003

# ADR-0035 M5 多引擎 SPI、RFT Grader DSL、Tool-Calling 安检与 VLM 双文件导出

- 状态：Accepted (M5)（2026-12-29）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/{ports,spec,rft_graders,template_guard,selector,model_export,llama_cpp}.py`、`src/ftflow/adapters/{unsloth_trl,mlx}.py`、`src/ftflow/api/`（`/api/rft/graders/{presets,test}`）、`scripts/fitness_check.sh`、`tests/test_architecture.py`、`AGENTS.md §1.1 / §1.3 / §5.3`、对应契约与离线单测
- 既有底座：`src/ftflow/core/ports.py`（`EngineAdapter` Protocol 与懒加载装配回调）、`src/ftflow/core/spec.py`（`ftflow/v1` Canonical Spec 与 RFC 6901 JSON Pointer 错误定位）、`src/ftflow/core/template_guard.py`（`O_NOFOLLOW|O_NONBLOCK` 只读快照检查、`THINK_MARKERS`、`TOOL_CALL_MARKERS`）、`src/ftflow/core/llama_cpp.py`（`RELEASE_MANIFEST` 未核验摘要时 fail-closed 退 `EXIT_PREFLIGHT = 10`，离线走 `FTFLOW_LLAMA_CPP_DIR`）、`src/ftflow/adapters/llamafactory.py`（既有单一引擎适配器）、`scripts/fitness_check.sh`（零棘轮架构门禁）
- 相关：`docs/spec/prd-v1.0.md §6.8`（`REQ-ADV-001`、`REQ-ADV-002`、`REQ-ADV-003`）、`§12.2`（M5 多引擎跃迁验收标准）；`docs/guide/strategy-and-painpoints-research-2026.md §4`（DAPO/FP16/FP8 RL、Grader DSL、Tool-Calling/Thinking Leakage、MLX `mlx-lm#654`、TorchAO QAT、NVFP4/MXFP4、`libmtmd` `mmproj` 与 `imatrix`）；`AGENTS.md` §1.1–§1.3、§2.6（R2/R4/R6/R9/R11）、§3.1–§3.3、§3.6（G1–G6）、§5.3 #1–#2、§6.0、§6.3；ADR-0028（评测与导出）、ADR-0033（Podman/Docker 双引擎与 `managed_venv`）、ADR-0034（跨平台内核与零新依赖原则）

## 背景

随 M4-A（ADR-0034）完成跨平台执行底座、Agent `--compact`、云卡 FinOps 与文档造数后，仓库推进 M5 多引擎跃迁。对照既有基线实测，存在 5 类核心瓶颈制约消费级 CUDA 与 Apple Silicon 本地/云卡后训练能力：

1. **单引擎与单步 Spec 耦合**：`core/ports.py` 原仅维护单一全局 `_engine_adapter`；`core/spec.py` 锁定 `SUPPORTED_TASKS = ("sft",)`、`SUPPORTED_BACKENDS = ("llamafactory",)` 且限制 `len(training.steps) <= 1`，无法表达 `SFT → DPO` / `SFT → GRPO` 多阶段链路及多后端路由。
2. **缺少 GRPO/DAPO、量化感知训练与 Apple Silicon 原生路径**：既有 `llamafactory` 适配器无原生 DAPO/GRPO FP8 RL、NVFP4/MXFP4 与 TorchAO QAT 能力；macOS 宿主现状走 PyTorch MPS（禁 QLoRA），未能发挥统一内存潜力，且 `mlx-lm` 已知存在量化权重直接 fuse 的缺陷（`mlx-lm#654`）。
3. **缺少面向非专家用户的可验证奖励抽象**：手写 Python reward 函数门槛高且易引入任意代码执行风险，缺乏声明式 Grader DSL 与隔离沙箱试跑接口。
4. **Agentic Tool-Calling 静态安检与 2026 模型显存估算不足**：混合思考模型若未检测 Thinking Leakage 或 `<think>` 配比，易在非思考模式下泄漏推理标签破坏结构化输出；`role: tool` 返回消息若未做 loss masking 会污染策略梯度；显存估算未覆盖 `cutoff_len`、DPO reference model、GRPO rollout 与视觉 token 开销。
5. **VLM 导出与量化校准门禁缺失**：`llama.cpp` `libmtmd` 缺少主模型 `.gguf` + `mmproj-*.gguf` 双文件导出链路，均匀量化缺少仅使用 `valid.jsonl` 的 `imatrix` 校准（须严守 R2 防泄漏），且导出后缺少 GGUF 二进制头（magic/version）校验门禁。

## 决策

```mermaid
flowchart TD
    subgraph SPEC["D1: 多引擎 SPI 与 Canonical Spec (REQ-ADV-001/002)"]
        CS["core/spec.py: SUPPORTED_TASKS (sft/dpo/grpo) + SUPPORTED_BACKENDS + MAX_TRAINING_STEPS=3"]
        FIELDS["ModelSpec.modality + DpoStepConfig + GrpoStepConfig + quant_scheme + Source(modelscope)"]
        PORTS["core/ports.py: keyed 注册表 + get_engine_adapter(backend) / select_engine_adapter"]
        CS --> FIELDS --> PORTS
    end

    subgraph GUARD["D4: Tool-Calling 安检与显存估算 (REQ-ADV-002/003)"]
        TG["core/template_guard.py: THINKING_LEAKAGE / THINK_RATIO_IMBALANCE / TOOL_ROLE_LOSS_MASKING / TOOL_CALL_SCHEMA_INVALID"]
        SEL["core/selector.py: 2026 目录 (28 条) + cutoff_len / DPO ref / GRPO rollout / vision"]
        TG -. "起跑预检与配比提示" .-> SEL
    end

    subgraph ADAPTERS["D2: 双新引擎适配器与零棘轮门禁 (REQ-ADV-001)"]
        LF["adapters/llamafactory.py (既有基线)"]
        UT["adapters/unsloth_trl.py (CUDA: DAPO / FP16 / FP8 RL / NVFP4 / QAT)"]
        MLX["adapters/mlx.py (Apple Silicon: mlx-lm / mlx-vlm / --dequantize fuse)"]
        FIT["scripts/fitness_check.sh: 4 引擎名仅限 core/spec.py"]
    end

    subgraph RFT["D3: 声明式 RFT Grader DSL (REQ-ADV-002)"]
        API["/api/rft/graders/{presets,test} (HTTP 禁用 python_sandbox)"]
        DSL["core/rft_graders.py: 5 类规则"]
        SBX["regex 与 python_sandbox: -I -S -X utf8 隔离子进程 (默认 fail-closed)"]
        API --> DSL --> SBX
    end

    subgraph EXPORT["D5: VLM 双文件 GGUF 与 imatrix 门禁 (REQ-ADV-003)"]
        EXP["core/model_export.py: 主模型 .gguf + mmproj-model-f16.gguf (--outtype f16)"]
        IMX["core/llama_cpp.py: llama-imatrix (仅 valid.jsonl, R2) + verify_smoke 头校验"]
        EXP --> IMX
    end

    SEL --> PORTS
    PORTS --> LF
    PORTS --> UT
    PORTS --> MLX
    FIT -. "CI 门禁" .-> CS
    DSL -. "Grader 规范" .-> UT
    LF --> EXP
    UT --> EXP
    MLX --> EXP
```

*图 1：M5 五项核心设计决策组件关系与边界流向：Canonical Spec 与 keyed SPI 注册表驱动三大适配器并受 `scripts/fitness_check.sh` 锁死；RFT Grader DSL（含 `-I -S` 隔离沙箱）、Tool-Calling/Thinking Leakage 安检与增强显存估算协同选型与起跑预检；导出侧统一经过 VLM `mmproj` 双文件导出、仅用 `valid.jsonl` 的 `imatrix` 校准及 GGUF magic/version 校验门禁（触发：`REQ-ADV-001`、`REQ-ADV-002`、`REQ-ADV-003` / `ADR-0035` / `AGENTS.md §2.6 R2`、`§3.1`、`§3.3`、`§6.3`）。*

### D1：多引擎 SPI 与 M5 Canonical Spec 扩展

1. **Keyed 注册表与选择器（`src/ftflow/core/ports.py`）**：
   - 将原单实例 `_engine_adapter` 扩展为按 backend key 索引的适配器注册表：`get_engine_adapter(backend: str | None = None) -> Any` 按键查找（未传名称或空白时返回默认适配器，空表懒触发装配回调），`select_engine_adapter(*, task, method, accelerator, modality="text", preferred=None) -> tuple[str, list[str]]` 按能力声明选择首个兼容引擎（全部被拒时汇总各适配器拒因）；未注册键、空适配器或无匹配引擎均显式抛出 `FtwError(..., code=EXIT_CONFIG)`。
   - `core/ports.py` 自身保持零引擎名字面量、零反向依赖，默认装配仍通过组合根回调懒注册（遵守 `AGENTS.md §3.1`、`§3.3 #1`、`§5.3 #2`：此时已具备第 3 个真实适配器，满足抽 SPI 判据）。
2. **Canonical Spec 扩展（`src/ftflow/core/spec.py`）**：
   - `SUPPORTED_TASKS = ("sft", "dpo", "grpo")`；
   - `SUPPORTED_BACKENDS = ("llamafactory", "unsloth_trl", "mlx")`；
   - `MAX_TRAINING_STEPS = 3`（允许 `SFT → DPO`、`SFT → GRPO` 等最多 3 阶段串行链路；超限返 `/training/steps`，且禁止在 `dpo`/`grpo` 后再回退到 `sft`）；
   - 新增/扩展 `Strict` 模型字段（全部 `extra="forbid"`）：
     - `ModelSpec.modality`（`Literal["text", "vision"] = "text"`，区分纯文本与 VLM 图文模态）；
     - `DpoStepConfig`（`beta`、`loss_type`、`ref_model`）；
     - `GrpoStepConfig`（默认 `loss_type="dapo"`、`num_generations`、`beta`、`max_completion_length`、`fp8_rollout` 与安全相对路径 `grader_path`）；
     - `quant_scheme`（`Literal["none", "nf4", "nvfp4", "mxfp4", "qat_int4"] = "none"`）；
     - `Source.type` 支持 `"modelscope"`（对齐国内拉取与离线镜像场景，与既有 `ModelSpec.source` 一致）。
   - 兼容性：既有仅含单步 `sft` 与旧字段的 `ftflow/v1` YAML 无需改写即可通过校验（新增字段均为可选并具备兼容默认值）；`TrainingStep.backend` 暂保留 `"unsloth"` 字面量以便校验期输出迁移至 `"unsloth_trl"` 的明确提示。

### D2：双新引擎适配器与四引擎名零棘轮门禁

1. **`src/ftflow/adapters/unsloth_trl.py`（CUDA 加速与 RL/QAT 适配器）**：
   - 覆盖 `SFT`、`DPO` 与 `GRPO-DAPO`，默认 `loss_type="dapo"`（对齐 TRL 最新默认以规避长度偏置与熵崩塌）；
   - RL 训练默认选用 **FP16** 而非 BF16，缓解 BF16 7-bit 尾数引发的训练-推理引擎 logprobs 失配；
   - 依据 GPU Compute Capability 门控高级精度特性：
     - `CC >= 8.9`（Ada / RTX 40 系列及以上）允许 **FP8 RL**；
     - `CC >= 10.0`（Blackwell / RTX 50 系列及以上）允许 **NVFP4 / MXFP4** 加载与训练；
   - 支持 **TorchAO QAT** 量化感知训练配方渲染，在 16-bit 权重下恢复低比特导出精度。
2. **`src/ftflow/adapters/mlx.py`（Apple Silicon 原生适配器）**：
   - 面向 Apple Silicon 统一内存宿主，通过 `mlx-lm`（纯文本）与 `mlx-vlm`（VLM）取代 PyTorch MPS 作为推荐本地路径，解锁 4/6/8-bit QLoRA 与图文微调；
   - 执行 adapter 融合导出时强制附加 **`--dequantize`**，绕开 `mlx-lm#654`（量化权重直接 fuse 导致数值失真/崩溃的已知缺陷）。
3. **零棘轮架构守卫（`scripts/fitness_check.sh`、`tests/test_architecture.py`）**：
   - 将引擎名字面量扫描正则扩展为 `'(llamafactory|unsloth|unsloth_trl|mlx)'|"(llamafactory|unsloth|unsloth_trl|mlx)"`，仍仅放行 `src/ftflow/core/spec.py`；
   - `tests/test_architecture.py` 同步覆盖 `'unsloth_trl'`/`"unsloth_trl"` 与 `'mlx'`/`"mlx"` 的 `spec.py` 白名单放行与其余 `core/` 文件拒绝断言，杜绝引擎分支泄漏进领域层。

### D3：声明式 RFT Grader DSL 与隔离子进程沙箱

1. **五类声明式规则（`src/ftflow/core/rft_graders.py`）**：
   - 支持面向非专家配置的 5 类规则组合（`RuleKind`）：`exact_match`、`regex`、`json_schema`、`python_sandbox` 与 `rubric_judge`；其中 `regex` 规则采用受限超时隔离子进程执行，防止恶意回溯引发 ReDoS；
   - 全部规则输入在边界使用 Pydantic v2 `Strict` 模型校验类型、阈值、权重与超时上限（`AGENTS.md §2.4 #1`）。
2. **`python_sandbox` fail-closed 隔离策略**：
   - 仅在显式启用时执行，以独立子进程启动并强制传递 **`-I -S`**（隔离模式 + 禁用 `site` 自动加载，固定 argv 数组，禁 `shell=True`），施加严格超时、内存/输出截断与最小环境变量集；
   - 默认策略为 **fail-closed**：未显式允许沙箱、规则缺失、子进程异常、超时或返回非有限数值均拒绝产出高分奖励，并在 `RuleOutcome` 中返回 `score`、`passed` 与 `reason`。
3. **控制面 API**：
   - 新增 `GET /api/rft/graders/presets`（返回内置安全模板清单）与 `POST /api/rft/graders/test`（针对样例输入/期望值试跑规则并返回 `BatchGraderReport` 分项得分与汇总结果）；HTTP `POST /api/rft/graders/test` 显式禁用 `python_sandbox`（请求传入 `allow_python_sandbox=True` 一律拒绝并返回 `EXIT_CONFIG` / HTTP `422`）。

### D4：Agentic Tool-Calling 安检、2026 模型目录与增强显存公式

1. **静态安检扩展（`src/ftflow/core/template_guard.py`）**：
   - 沿用现有只读 `O_NOFOLLOW|O_NONBLOCK` 快照与样本限额机制（零联网、防软链/FIFO 竞态），新增 4 类检查码：
     - **`THINKING_LEAKAGE`**：检测 `assistant` 消息未闭合 `<think>`、孤立 `</think>`、内联 `<tool_call>...</tool_call>` 块或 `tool_calls` 参数中泄漏思考标签；
     - **`THINK_RATIO_IMBALANCE`**：检测混合思考数据集中思考样本占比失衡风险；
     - **`TOOL_ROLE_LOSS_MASKING`**：校验含 `role: tool` 消息的样本或模板是否配置 loss masking（防止将工具回包当作策略输出计算梯度）；
     - **`TOOL_CALL_SCHEMA_INVALID`**：校验结构化 `tool_calls` 的 `function.name`/`function.arguments` JSON 合法性及孤立 `role=tool` 顺序（须紧跟含 `tool_calls` 或 `<tool_call>` 的 `assistant` 消息）；内联 `<tool_call>...</tool_call>` 块当前仅检测思考标签泄漏，不解析其内部 JSON。
2. **2026 模型目录与显存估算（`src/ftflow/core/selector.py`）**：
   - 实盘 `selector.py` 共含 **28 条**模型目录项，本次 M5 新增 **8 条**：`Qwen3.5-{0.8B,4B,9B}`、`Qwen3-VL-{4B,8B}-Instruct`、`gemma-4-{E2B,E4B}-it`、`FunctionGemma-270M-it`（`gpt-oss-20b` 与 `PaddleOCR-VL-0.9B` 为后续规划（未落盘））；
   - 增强显存估算公式在原有参数量/精度/LoRA 基础上纳入 4 项增量开销：**`cutoff_len`**（长序列 KV/激活缩放）、**DPO ref**（参考模型常驻/卸载权重开销）、**GRPO rollout**（多候选并发采样 KV 与缓冲）、**vision**（图像编码器与动态分辨率视觉 token 开销）。

### D5：VLM `mmproj` 双文件 GGUF 导出、`imatrix` 校准与二进制头校验门禁

1. **VLM 双文件导出（`src/ftflow/core/model_export.py`）**：
   - 针对多模态视觉模型（对齐 `llama.cpp libmtmd`），成对导出主模型 `.gguf` 与固定命名投影器 **`mmproj-model-f16.gguf`**（固定 `--outtype f16`，当前无 `q8_0` 选项）；写 manifest 前校验目标文件存在且非软链，缺失或非法即视为导出失败并阻断发布。
2. **严格防泄漏的 `imatrix` 校准（`src/ftflow/core/llama_cpp.py`、`src/ftflow/core/model_export.py`）**：
   - `imatrix` 重要性矩阵校准数据来源**严格限定为项目只读 `valid.jsonl`**（严禁使用 `train.jsonl` 或未切分原始语料，防止过拟合与评测/校准边界混乱，遵循 `AGENTS.md §2.6 R2`）；`valid.jsonl` 缺失或包含越界软链时 fail-closed 报错并退出。
   - 继续遵守既有 `llama_cpp.py` 安全边界：在官方 SHA-256 清单未联网录入核验前保持 `verified=False` 与 `EXIT_PREFLIGHT = 10` fail-closed，离线通过 `FTFLOW_LLAMA_CPP_DIR` / 受控工作区缓存 / `PATH` 探测转换与量化工具。
   - `describe_model_export` 在非干跑（`dry_run=False`）模式下暂不支持向后台 CLI 透传 `use_imatrix`、`export_mmproj`、`verify_smoke` 三项新选项（保持 fail-closed 拒绝）。
3. **GGUF magic/version 校验门禁**：
   - 当 **`verify_smoke=True`** 时执行 `verify_gguf_artifact` 双文件校验（主模型 `.gguf` 与可选 `mmproj-model-f16.gguf`），检查常规文件、最小体积、GGUF magic 字节（`GGUF`）与受支持版本号范围，失败即阻断（`EXIT_EXPORT = 8`）；写入 manifest 的 `gguf_verification` 含 `path`/`size`/`magic`/`version` 字段，文件级 `sha256` 位于 `manifest.files` 供证据目录（`AGENTS.md §6.7`）追溯。

## 被否方案

- **继续在 `core/` 通过 `if backend == "..."` 分支兼容多引擎**：违反 `AGENTS.md §3.3 #1` 零引擎分支原则，每增一引擎均污染领域层；改为 `core/ports.py` keyed 注册表并由 `scripts/fitness_check.sh` 锁死 4 个引擎名。
- **使用 `exec()` 或无隔离 `python -c` 运行用户 RFT Python 奖励脚本**：存在宿主机凭据泄露与文件破坏风险；改为 `-I -S` 隔离子进程且默认 fail-closed。
- **在 Apple Silicon 上继续扩写 PyTorch MPS 兼容补丁**：MPS 无法稳定提供统一内存 QLoRA 与原生 VLM 训练体验；改为独立 `mlx` 适配器并强制 `--dequantize` fuse。
- **允许使用 `train.jsonl` 生成 `imatrix` 或跳过 `mmproj` 仅导出主模型**：前者违反 R2 数据隔离口径且校准易偏置，后者会导致 `libmtmd` 推理完全丧失视觉能力。
- **在控制面强绑定 `unsloth`/`trl`/`mlx` Python 包导入**：破坏零新控制面依赖与 Linux/Windows/macOS 跨平台安装兼容性（`AGENTS.md §1.1`、`ADR-0034`）；适配器仅渲染配方与受控 CLI argv，在目标运行环境独立进程执行（`AGENTS.md §3.3 #3`）。

## 后果、风险与回滚

- **正面后果**：打通单机/云卡 CUDA 与 Apple Silicon 双生态 3 后端路由及最多 3 阶段 `SFT → DPO/GRPO` 训练链路；领域核心维持零引擎分支与零新第三方依赖；非专家用户可通过声明式 Grader DSL 与静态安检提前拦截奖励异常与 Thinking Leakage；VLM 导出具备双文件完整性、`valid.jsonl` 校准防泄漏与 GGUF 头校验三重保护。
- **风险与缓解**：
  1. **Compute Capability 探测误判**：`CC >= 8.9` / `CC >= 10.0` 探测缺失或返回异常时，保守回退至标准 FP16/LoRA 路径，不盲目开启 FP8 RL 或 NVFP4/MXFP4。
  2. **`python_sandbox` 资源逃逸**：`-I -S` 隔离子进程配合超时与最小环境变量可防常规误操作与依赖污染，但非内核级容器强隔离；面向不可信多租户仍须叠加容器隔离或禁用 `python_sandbox`（默认 fail-closed）。
  3. **`mlx-lm#654` 与版本漂移**：强制 `--dequantize` 规避量化权重直接融合缺陷；升级 `mlx-lm`/`mlx-vlm` 或 `unsloth`/`trl` 版本前先跑契约测试与真机冒烟（`AGENTS.md §3.3 #4`）。
  4. **GGUF 头校验不等于语义无损**：magic/version 校验仅拦截损坏或非 GGUF 文件，导出精度回退仍须配合导出后复测门禁与实机推理抽检。
  5. **未真机验证边界声明**：当前 `2026-12-29` 基线仅在无 GPU Linux VM 完成离线验证；CUDA `unsloth_trl`（DAPO/FP8/NVFP4/QAT）、Apple Silicon `mlx-lm`/`mlx-vlm`（`--dequantize` fuse）、`llama-imatrix` 与 `mmproj` 双文件 GGUF 实机推理均列为待验证项，须在目标硬件实测附日志后再销账（见 `AGENTS.md §1.3`）。
- **回滚**：D1–D5 按模块解耦且 `ftflow/v1` Spec 增量字段向后兼容（`llamafactory` 仍为默认后端），任一新适配器或检查项均可单独回退或通过配置切回 `llamafactory` 与纯 `sft` 路径，无 DB 破坏性迁移。

## 验收判据（GWT）

1. **`REQ-ADV-001`（多引擎 SPI 与零棘轮守卫）**：Given `core/ports.py` 注册 `llamafactory`/`unsloth_trl`/`mlx` 三适配器，When 运行 `bash scripts/fitness_check.sh` 与 `uv run pytest tests/test_architecture.py`，Then 退出码为 `0`；在除 `core/spec.py` 外任一 `core/*.py` 写入 `'llamafactory'`/`'unsloth'`/`'unsloth_trl'`/`'mlx'`（单双引号）均被门禁拒绝（返回非 `0`）。
2. **`REQ-ADV-001`（双新适配器策略）**：Given CUDA `CC = 8.9` / `10.0` 与 Apple Silicon 目标能力声明，When 调用 `unsloth_trl` 与 `mlx` 适配器渲染配置与命令，Then `unsloth_trl` 默认 `dapo` + FP16、按 `CC` 阈值门控 FP8 RL 与 NVFP4/MXFP4 并支持 TorchAO QAT，`mlx` 导出命令必含 `--dequantize`；旧单步 `sft` YAML 仍通过 `core/spec.py` 校验。
3. **`REQ-ADV-002`（Spec 扩展与 Grader DSL）**：Given 最多 3 阶段（`SFT → DPO/GRPO`）Spec 与含 5 类规则（`exact_match`/`regex`/`json_schema`/`python_sandbox`/`rubric_judge`）的 Grader 定义，When 校验 Spec 与调用 `/api/rft/graders/{presets,test}`，Then 合法链路通过且超 3 步返回 `/training/steps` 错误；`python_sandbox` 以 `-I -S` 隔离子进程执行，超时或未授权时默认 fail-closed，HTTP `POST /api/rft/graders/test` 传 `allow_python_sandbox=True` 拒退 `EXIT_CONFIG` / HTTP `422`，`regex` 在超时隔离子进程执行防 ReDoS。
4. **`REQ-ADV-002`（Tool-Calling 与显存估算）**：Given 含泄漏 `<think>`、失衡思考占比、未 mask `role: tool`、非法 `tool_calls` JSON 或孤立 `role=tool` 的样本，When 运行 `template_guard`，Then 分别报出 `THINKING_LEAKAGE`/`THINK_RATIO_IMBALANCE`/`TOOL_ROLE_LOSS_MASKING`/`TOOL_CALL_SCHEMA_INVALID`（内联 `<tool_call>` 块仅检查思考标签泄漏）；`selector.py` 估算结果随 `cutoff_len`、DPO ref、GRPO rollout 与 vision 开关单调递增。
5. **`REQ-ADV-003`（VLM 双文件导出、`imatrix` 与头校验）**：Given VLM 导出请求与 `valid.jsonl`，When 触发 GGUF 导出（`verify_smoke=True`），Then 产出主模型 `.gguf` + `mmproj-model-f16.gguf`（`--outtype f16`），写 manifest 前确认存在且非软链，完整 GGUF magic/version/size 双文件校验执行并阻断异常产物（`gguf_verification` 含 `path`/`size`/`magic`/`version`，`sha256` 位于 `manifest.files`）；`imatrix` 仅接受 `valid.jsonl`（拒绝 `train.jsonl` / 缺失路径，R2）；`describe_model_export` 非干跑暂不透传新三选项（fail-closed）；`llama.cpp` 未核验摘要时仍 fail-closed 退 `EXIT_PREFLIGHT = 10`。
