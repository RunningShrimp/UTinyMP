# 阶段 3 · 硬件感知的算法与训练方法选择器（设计稿 · 待评审）

> 日期 2026-11-12｜上游：[00-overview.md](00-overview.md)｜验收编号：REQ-SEL-001~006（按本文 §7 GWT 顺序，总览已登记）
> 选择规则依据：`docs/guide/finetune-research.md`（§2.7 显存估算、§2.8 适用建议、§5.3 超参）、`docs/guide/efficient-training-research.md`（§2.3 12G 开关清单、§3.2 LoRA 默认配方、§3.3 QLoRA 边界、§4.4 小模型、§5.4 GRPO 显存）。

## 1 代码库现状（探查结论）

| 事实 | 位置 | 影响 |
| --- | --- | --- |
| `TrainingStep` 已有 `task: Literal["sft","dpo","grpo"]`（默认 sft）、`method: Literal["full","lora","qlora"]`（默认 qlora）、`backend: Literal["llamafactory","unsloth"]` | `src/ftflow/core/spec.py` | 方法枚举已预留，选择器只产出值，不加新枚举 |
| 语义校验只放行 `SUPPORTED_TASKS = ("sft",)`，越界任务按 JSON Pointer 报 SpecError | `spec.py` 语义校验段 | DPO/GRPO 在规则表预留，但写入会被拒 |
| **精度无字段**：`recipe_method()` 只把 method 映射成 `(finetuning_type, quantization_bit)`，bf16/fp16 不进配方；超参散在 `hyperparameters`/`backend_options` 两个自由 dict | `spec.py`；`core/generator.py` | 需新增 precision 与效率开关字段 |
| LoRA 配方未设 rank/target_modules（引擎落默认 8），与调研 rank=16 结论冲突；cutoff_len 静态默认 1024 | `generator.py` | 需新增 `lora` 子模型，cutoff 改按样本 p95 推导 |
| 能力声明目前只是 AGENTS §3.3 的规则不是数据：代码仅有单 adapter、`method_problem()`（QLoRA 缺 bitsandbytes 报错）与 `has_gpu()` 三值探测（nvidia-smi → torch CUDA/MPS） | `src/ftflow/adapters/llamafactory.py` | 能力表首次落成数据结构，core 经组合根读取 |
| 远端只采到「有 nvidia-smi 路径」：`probe()` 返回 uname/python/gpu 路径/agent 目录；`PREFLIGHT_SCRIPT` 另有 `df` 磁盘与 podman/docker | `src/ftflow/deploy/remote.py` | 显存容量/驱动/CC/CUDA 版本全缺，需扩探测脚本 |
| 显存仅在训练期采样（nvidia-smi `memory.used`，峰值落 vram.json），无静态容量查询；容器 GPU 走 `gpu_plan()`（CDI → 显式绑定，非 Linux 拒） | `core/vram.py`；`remote.py` | 复用同款查询模式扩 `memory.total`；CUDA-only 开关与 MPS 分开判 |

## 2 硬件能力模型

新增 `src/ftflow/core/hardware.py`（Pydantic，core 无框架依赖）：

```python
class HardwareProfile(Strict):
    target: str                       # "local" 或远端 alias
    accelerator: Literal["cuda", "mps", "cpu"]
    gpu_name: str | None              # "NVIDIA GeForce RTX 4070 Ti"
    gpu_count: int = 1
    vram_total_mib: int | None        # CUDA 卡才有；MPS 统一内存为 None
    compute_capability: float | None  # 8.9 = Ada；查不到为 None
    bf16_supported: bool              # 判定规则见 R3
    driver_version: str | None
    cuda_version: str | None
    memory_gb: int | None             # 系统内存（MPS 上限折算、offload 判断）
    disk_free_gb: int | None
    arch: Literal["x86_64", "arm64", "unknown"]
    collected_at: str                 # ISO 时间戳
```

采集：本机走 `hardware.collect_local()`（一条 `nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap`，与 vram.py 同模式；MPS 走 torch + sysctl）；远端由 `deploy/remote.py` 新增 `collect_hardware()` 经 ssh 执行同一条查询脚本（沿用 PROBE_SCRIPT 惯例），磁盘沿用 PREFLIGHT 的 `df` 口径。MPS 与 CUDA 用同一结构表达差异：MPS 上 `vram_total_mib=None`、上限按 `memory_gb×0.6` 折算，`accelerator="mps"` 直接触发 R2 的 QLoRA/unsloth 拒绝。缓存落 `~/.ftflow/hardware/<target>.json`；**过期检测**：`collected_at` 超 24 小时，或本次 `(gpu_name, driver_version, vram)` 指纹与缓存不符即重采并重算，旧推荐标 `stale`（警告，不阻断）。

## 3 选择器规则引擎（core/selector.py，纯函数）

输入 `TaskBrief{task, sample_count, p95_tokens, goal, code_heavy}` + `HardwareProfile` + 基座候选白名单（Qwen2.5/Qwen3 0.5B~14B，取自 `core/models.py` 本地缓存）；输出 `Recommendation{choices, warnings, alternatives}`，每项带 `rule_id + 依据章节 + 显存算式`。显存公式（finetune-research §2.7）：全参 `params_b×16`；bf16 LoRA `params_b×2+2`；QLoRA `params_b×0.52+3`；可行判据 `≤ vram×0.9`（12G 卡即 10.8 GB）。

| # | 规则 | 阈值与动作 | 依据 |
| --- | --- | --- | --- |
| R0 | 基座规模 | 默认取 R1 可行的最大候选；`goal=冒烟` → ≤1B；12G 主推 0.6B~4B（Qwen3-4B 为微调最优基座） | efficient §4.4 |
| R1 | 显存筛查 | 逐候选算三法显存；全参 7B=112 GB 判「需多卡/ZeRO，单机拒绝」 | finetune §2.7 |
| R2 | 方法 | ①全参可行且样本≥50k 且非 code_heavy → full；②否则 bf16 LoRA 可行 → lora；③不可行 → qlora；④MPS：拒 qlora（bitsandbytes 无 MPS 后端）、拒 backend=unsloth，仅 lora 且基座 ≤1B；⑤code_heavy 标「LoRA 劣于全参」风险，放不下全参建议换目标机而非降级量化 | finetune §2.8；efficient §3.2/3.3 |
| R3 | 精度 | `CC≥8.0 → bf16`（Ada 8.9 全速）；`CC<8.0 → fp16`（+loss scaler）；CC 未知 → bf16+「未确认」警告；MPS(M4) → bf16 | finetune §5.3 bf16/fp16 段 |
| R4 | 效率开关 | cuda 且 CC≥8.0：`flash_attn=fa2`；模型在 Liger 支持列表（常量表）→ `enable_liger_kernel=true`（标 0.9.5 兼容风险 issue #5542）；sft 且 p95≤cutoff/2 → `packing+neat_packing=true`；`optim=adamw_8bit` 仅 full；MPS 全关；全参放不下时备选卡片给 GaLore/offload（P1，不默认开） | efficient §2.3 |
| R5 | 超参 | `rank=16、alpha=32、target_modules=all_linear`；lr：qlora 2e-4 / lora 1e-4 / full 1e-5（LoRA 有效 lr≈全参 10×）；cosine、warmup_ratio 0.03；epochs：<1k→3、1k~10k→2、>10k→1；`cutoff_len=clamp(p95×1.2, 512, 2048)` 上取 128 倍数，p95 缺失回退 1024；`bs=1、grad_accum=16`（等效 16），QLoRA 且剩余显存≥4GB → bs=2 | finetune §5.3；efficient §3.2 |
| R6 | 未来方法 | task∉{sft} → 输出「本版不支持（SUPPORTED_TASKS=sft，走 ADR 里程碑）」；GRPO 预留行：0.5B~4B 12G 可行（LoRA/QLoRA + num_generations=8 起步）、7B 全参 40~80 GB 拒 | spec.py 校验段；efficient §5.4 |

方法与后端的最终判定不进 core 硬编码：selector 输出需求向量（task/method/precision/量化/加速器），由 adapter 能力表（首次落成 `ADAPTER_CAPABILITIES` 数据结构）在组合根判定，不满足给候选与原因——对齐 AGENTS §3.3 #2 与 fitness check「core 无引擎字面量」。

## 4 三入口一致性

**Spec 新增字段**（见总览 §4.5，全部向后兼容；~~升 DSL 小版本~~ → apiVersion 恒为 `ftflow/v1`，扩展只走可选段 + schema 快照，不升版本（2026-11-15，原因：`core/spec.py` 的 apiVersion 为 `Literal["ftflow/v1"]`，全仓无 DSL 版本字段与迁移函数）；schema 快照同步）：

```python
class LoraSpec(Strict):
    rank: int = 16
    alpha: int = 32
    target_modules: Literal["all_linear", "attention"] = "all_linear"

class EfficiencySpec(Strict):        # None = 由选择器默认决定
    liger: bool | None = None
    flash_attn: bool | None = None
    packing: bool | None = None
    offload_optimizer: bool | None = None

TrainingStep += precision: Literal["bf16", "fp16"] | None = None
TrainingStep += lora: LoraSpec = LoraSpec()
TrainingSpec += efficiency: EfficiencySpec = EfficiencySpec()
TrainingSpec += target: str | None = None   # 选型依据的目标机 alias；None = 本机
```

- **对话入口**：agent 调结构化工具 `selector.recommend(brief, target)`，卡片确认后经 API（写操作带 `Idempotency-Key`）调 `patch_spec`（已有段级更新 + 重校验）写入上表字段；`training.target` 同时写入，选型与执行目标绑定。
- **GUI**：表单默认值取 `GET /projects/{name}/recommend`（只读）——同一决策表、同一函数，不复制第二套规则；用户改选的字段记 `source=user`，展示区分「推荐值 / 用户改选」。确认落盘走 `POST /projects/{name}/recommend/apply`，必须带 `Idempotency-Key`；GET 带 `apply` 参数返回 422。
- **YAML 直填**：选择器只校验 + 警告，不静默覆盖（对齐 AGENTS §3.6「不静默覆盖手改」）：`validate` 对已填 Spec 跑选择器体检，输出 JSON Pointer 定位的 warning（如 `/training/steps/0/lora/rank: 8 低于推荐 16，依据 efficient-training §3.2`），不改文件；另提供 `ftflow select <name>`（缺省 dry-run，`--apply` 才写 Spec）输出建议 diff。

## 5 推荐卡片与冲突处理

对话卡片固定五段（示例：12G + 7B + 5k 样本）：

```
[主推荐] Qwen2.5-7B · QLoRA(基座NF4) · bf16 · rank16/全线性层 · lr 2e-4 · cutoff 1024 · bs1×ga16
  显存 ≈6.6GB / 10.8GB（式：7×0.52+3）｜依据：finetune §2.7/§2.8、efficient §3.2
  开关：liger ✓ fa2 ✓ packing ✓（efficient §2.3 P0）
[备选1] Qwen3-4B · bf16 LoRA（≈10GB，质量更稳，efficient §4.4）
[备选2] 换 24G 目标机 → 7B bf16 LoRA（≈16GB）
[不支持] task=dpo/grpo：本版仅 sft
[一键确认 / 改选]
```

冲突处理：用户坚持放不下的组合（如 12G + 7B bf16 LoRA）→ 不静默改、不在 Spec 层拦截（显存是建议不是契约），输出算式（`7×2+2=16GB > 10.8GB`）+ 三条出路（QLoRA 6.6GB / 降基座 / 换目标机）+ warning 落 `state/recommend/<project>.json`；真 OOM 由运行期预检与 `diagnose()` 的 OOM 识别（`adapters/llamafactory.py`）兜底，自愈白名单（batch/grad_accum/cutoff）继续生效。

## 6 时序图

```mermaid
sequenceDiagram
    participant U as 用户(对话/GUI/YAML)
    participant A as Agent/API 组合根
    participant S as core/selector
    participant H as core/hardware + deploy/remote
    participant C as adapter 能力表
    U->>A: 简报(任务/数据量/目标)
    A->>H: 取画像(指纹校验, 过期重采)
    H-->>A: HardwareProfile
    A->>S: recommend(brief, profile, 白名单)
    S->>C: 需求向量 → 能力判定
    C-->>S: 可行/不可行 + 原因
    S-->>A: Recommendation(rule_id + 算式)
    A-->>U: 推荐卡片(主推+备选+理由)
    U->>A: 确认或改选
    A->>A: patch_spec 写入 Spec(幂等键)
    A-->>U: Spec diff + validate 结果
```

## 7 验收判据（GWT）

1. **REQ-SEL-001** Given 12G 目标机（CC 8.9）+ 7B + 5k 样本，When recommend，Then 主推 QLoRA（lr 2e-4、rank16、liger/fa2/packing 全开），bf16 LoRA 被拒且理由含「16GB > 10.8GB（12G×0.9）」。
2. **REQ-SEL-002** Given 同机 + 1.7B 候选，When recommend，Then 主推 bf16 LoRA（≈5.4GB），QLoRA 列备选并注明「质量 gap 小、时间 -30%（efficient §3.2）」。
3. **REQ-SEL-003** Given MPS 本机，When recommend 含 qlora 或 backend=unsloth，Then 拒绝（bitsandbytes/unsloth 无 MPS 后端），改推 ≤1B bf16 LoRA。
4. **REQ-SEL-004** Given CC=7.5 老卡，When recommend，Then precision=fp16 并引用 finetune §5.3。
5. **REQ-SEL-005** Given task=grpo，When recommend，Then 输出「本版不支持」并附 GRPO 显存参考（efficient §5.4）。
6. **REQ-SEL-006** Given YAML 直填 7B+bf16 LoRA 到 12G 工程，When validate，Then 文件不变，warning 定位 `/training/steps/0` 并含显存算式与三条出路。

## 8 开放问题（并入总览 §8）

总览 #10（CC 读不到的降级口径）、#11（Liger×LF 0.9.5 兼容矩阵维护）、#12（vram.json 实测回填校准）；多卡/ZeRO 进规则表的时机（首版单机，§5.3 #1）；GRPO 落地时 rollout 引擎与 `runtime.gpu` 容器规划的关系。
