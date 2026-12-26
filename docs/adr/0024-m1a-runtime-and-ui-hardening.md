REQ: REQ-FIX-001, REQ-FIX-002, REQ-FIX-003, REQ-FIX-004, REQ-FIX-005, REQ-FIX-006, REQ-FIX-007

# ADR-0024 M1-A 运行时与 UI 关键断点清零（架构硬化）

- 状态：已接受（2026-12-26）
- 决策者：rs + AI 审查
- 影响范围：`src/ftflow/core/paths.py`、`src/ftflow/core/workspace.py`、`src/ftflow/core/models.py`、`src/ftflow/core/doctor.py`、`src/ftflow/cli/main.py`、`src/ftflow/core/verify.py`、`templates/project/requirements.txt.tpl`、`docker/ftflow-train-gpu.Dockerfile`、`templates/project/eval.py.tpl`、`templates/project/serve/app.py.tpl`、`src/ftflow/core/generator.py`、`src/ftflow/core/drift.py`、`src/ftflow/core/profile.py`、`src/ftflow/agent/proposals.py`、`templates/project/build_data.py.tpl`、`src/ftflow/adapters/container.py`、`src/ftflow/core/runner.py`、`src/ftflow/supervisor/worker.py`、`src/ftflow/supervisor/service.py`、`src/ftflow/deploy/remote.py`、`src/ftflow/deploy/dispatch.py`、`src/ftflow/supervisor/recovery.py`、`src/ftflow/supervisor/monitor/evaluator.py`、`src/ftflow/api/routes_ops.py`、`web/src/lib/api.ts`、`web/src/components/{NewProjectModal,ChatView,RecommendCard,PlaygroundPanel,EditConfirmCard}.tsx`、`web/scripts/check_m1a_fixes.mjs`（新建）
- 相关：`docs/spec/prd-v1.0.md` §6.2（`REQ-FIX-001~007`）、`§8.3 #10`（`OQ-10`）、ADR-0001（单体 + 子进程）、ADR-0002（容器边界）、ADR-0003（生成物契约 G1–G6）、ADR-0013（训练镜像）、ADR-0017（修改回路与漂移）、ADR-0021（统一退出码与执行信号）、ADR-0022（Web 新建/上传/Playground）、ADR-0023（模型权重导出与环境体检）；`AGENTS.md` §2.3、§2.4、§2.6（R1/R4/R6/R7/R8/R9/R11）、§3.1–§3.6、§6.0、§6.3

## 背景

PRD v1.0 §1.2 与 §6.2 盘点了现有代码库在进入 M1 新功能开发前必须清零的 7 项运行时与 UI 真 Bug（`REQ-FIX-001~007`）：

1. **QLoRA 评测/试聊默认 fp32 必 OOM 与 GPU 镜像缺依赖（`REQ-FIX-001`）**：`templates/project/eval.py.tpl` 与 `templates/project/serve/app.py.tpl` 无条件以 fp32 加载基座，7B QLoRA 产物评测/试聊立刻 OOM；`src/ftflow/core/verify.py` 的 `PINNED` 正则拒绝 PEP 508 平台条件标记（如 `; sys_platform == "linux"`），阻断在 `requirements.txt.tpl` 中锁定 Linux 专属 `bitsandbytes`；`docker/ftflow-train-gpu.Dockerfile` 未安装 `bitsandbytes`、`liger-kernel`、`flash-attn`（而 `core/selector.py` 会推荐它们）。
2. **ModelScope 快照缓存路径分裂（`REQ-FIX-002`）**：`src/ftflow/core/models.py` 写入并解析 `<workspace>/cache/models/<Org--Name>/snapshots/<rev>`，但 `eval.py.tpl` 与 `serve/app.py.tpl` 只查 `$MODELSCOPE_CACHE` 与 `~/.cache/modelscope` 下的 `{hub/models,hub,models,""}/<Org>/<Name>/config.json`，导致 `ftflow pull` 后的本地快照无法被评测/试聊命中而触发二次联网下载。
3. **推荐写回丢字段与新建向导绕过 `auto_method`（`REQ-FIX-003`）**：`web/src/components/NewProjectModal.tsx` 硬编码 `method="qlora"`，绕过后端 `auto_method=(payload.method is None)` 探测；`src/ftflow/core/generator.py:apply_recommendation()` 未写回 `model.id`、`scheduler`、`warmup_ratio`，且 `SPEC_PARAM_MAP` / `_recipe_values()` 缺 `lr_scheduler_type` 与 `warmup_ratio` 双向映射。
4. **中文 token 估算偏低与硬编码截断（`REQ-FIX-004`）**：`src/ftflow/core/profile.py` 固定用 `chars/4` 低估中文 token 2–4 倍，导致推荐 `cutoff_len` 偏小；`profile.py` 与 `templates/project/build_data.py.tpl` 默认 `max_chars=2048` 会静默丢弃长中文问答与 CoT 样本。
5. **容器训练缺确定性命名与缓存挂载（`REQ-FIX-005`）**：本地容器训练（`core/runner.py`）返回 `KIND_TRAIN` 而非 `.container` 后缀，导致 `supervisor/service.py:_stop_container_gracefully()` 跳过 `podman stop`；`runner.py:prepare_run()` 无条件重写 `final_argv` 覆盖了 `service.py:start_detached()` 预先注入的 `--name ftflow-<job_id>`，且前台 `execute()` 也不带 `--name`；`adapters/container.py:train_command()` 未挂载工作区缓存目录与 Hub 环境变量，`deploy/remote.py:container_train_argv()` 未注入 `--name ftflow-<job_id>`。
6. **OOM 检测窗口过窄与白名单耗尽空审批（`REQ-FIX-006`）**：`src/ftflow/supervisor/recovery.py` 的 `LOG_TAIL_LINES = 8` 易漏掉多行 traceback 顶部的 OOM 信息且缺 `cublas_status_alloc_failed` 匹配；白名单耗尽时 `plan.fixes == ()`，调用 `decide_approval(..., approved=True)` 成为无副作用空操作（no-op），且 `Fix.before/after` 仅支持 `int`，无法表达 `method` / `precision` 变更。
7. **体检缓存目录口径分裂与 4 处前端 Bug（`REQ-FIX-007`）**：`src/ftflow/core/doctor.py` 检查并创建 `.cache/`，与 `workspace.py` / `models.py` / `cli/main.py` 的 `cache/` 不一致；`ChatView.tsx` 建会话首轮即 `failed` 时不拉取完整消息而丢失错误文本；`RecommendCard.tsx` 将备选方案、提示与成功 diff 误渲染为红色 `.errors`；`PlaygroundPanel.tsx` 手动刷新时锁死 `starting` 无法回落 `stopped`；`EditConfirmCard.tsx` 并排渲染两个完全相同的确认按钮。

## 决策

### 决策 1：统一工作区模型缓存目录常量（`REQ-FIX-007`）

- 在叶模块 `src/ftflow/core/paths.py` 定义 `WORKSPACE_CACHE_DIR = "cache"`（零新依赖，避免 `core` 模块间循环依赖）。
- 统一复用处：`src/ftflow/core/workspace.py`（`WORKSPACE_DIRS` 与 `ftflow.yaml` 的 `cache` 键值）、`src/ftflow/core/models.py`（`platform_cache`）、`src/ftflow/core/doctor.py`（`WHITELIST_WORKSPACE_DIRS`、`_check_model_cache`、`plan_fixes`）与 `src/ftflow/cli/main.py`（`_cmd_pull`）。
- **明确不改动**：`src/ftflow/core/runner.py:TRAIN_VENV_PYTHON` 与 `src/ftflow/adapters/llamafactory.py:TRAIN_VENV_BINARY` 中的 `.cache/train-venv` 路径保持原样（它存放的是隔离训练虚拟环境，并非模型权重缓存）。
- **未初始化工作区守卫**：`doctor._check_model_cache()` 仅当 `(root / WORKSPACE_FILE).is_file()` 为真时才允许置 `auto_fixable=True`，避免在非 workspace 目录诱导 `--fix` 建目录。
- **不变量**：工作区模型缓存目录名在 `paths.py` 唯一定义；由于 `init_workspace()` 会预先创建 `root / "cache"`（而不会创建 `agent/audit`），既有 `tests/test_doctor.py` 与 `tests/test_cli_m12.py` 中预期缓存缺失的用例须显式 `shutil.rmtree(root / WORKSPACE_CACHE_DIR)` 后再断言。

### 决策 2：G4 纯标准库 PEP 508 标记校验与 GPU 镜像依赖补齐（`REQ-FIX-001`）

- **零控制面新依赖（`AGENTS.md §2.1 #4`）**：`pyproject.toml` 与 `uv.lock` 保持零变更。在 `src/ftflow/core/verify.py` 内使用纯标准库实现 PEP 508 环境标记校验器（不 `import packaging`）：
  - 需求行按首个 `;` 拆分为 `<spec>` 与可选 `<marker>`。
  - `<spec>` 必须满足原有 `PINNED` 精确等号锁版本规则（`name==version`，拒绝 `>=` / `~=` / 无版本 / 空等号）。
  - `<marker>` 若存在，必须非空并通过轻量递归下降文法校验：支持圆括号分组、`and` / `or` 逻辑连接、比较符（`==`, `!=`, `<`, `<=`, `>`, `>=`, `===`, `~=`, `in`, `not in`）、标准 PEP 508 变量名（如 `sys_platform`, `platform_machine`, `python_version`, `os_name` 等）与单/双引号字符串字面量；尾随垃圾字符或非法运算符判 G4 错误。
  - **注释行检查边界（`verify.py:303-307`）**：说明性散文注释（如 `# 依赖按段分组...`）不得误报；仅当注释体本身匹配合法 `name==ver[; marker]` 锁版本需求行时，才报 `"依赖被注释掉，视为未钉死"`。
- **剥离 marker 的锁比对**：`verify._pinned_versions()` 与 `generator._engine_version()` 在提取版本号时均剥离 `; <marker>`（并 `.strip()`），确保 `ftflow.lock` 的 `engine.version` 比对始终得到纯版本串（如 `0.9.5`）。
- **生成工程依赖模板（维持 3 段）**：`templates/project/requirements.txt.tpl` 保持 `# --- base: 数据管线 ---`、`# --- train ---`、`# --- serve ---` 三段不变，在 `# --- train ---` 段新增：
  - `bitsandbytes==0.51.0; sys_platform == "linux"`
- **GPU 训练镜像补齐（`docker/ftflow-train-gpu.Dockerfile`）**：
  - 依据 `docs/guide/efficient-training-research.md` §2.3（`enable_liger_kernel` / `flash_attn: fa2` / `QLoRA`）及 2026-12 PyPI 发布事实，在 `docker/ftflow-train-gpu.Dockerfile` 固定版本追加：
    - `bitsandbytes==0.51.0`（2026-12-11 发布，官方 `manylinux_2_24` wheel 支持 CUDA 11.x–13.x；与 `requirements.txt.tpl` 同版）
    - `liger-kernel==0.8.6`（2026-12-03 发布，纯 Triton + PyTorch，已声明支持 Transformers v5，对齐 `transformers==5.6.0`）
    - `flash-attn==2.8.3`（使用 `--no-build-isolation` 安装；**避免不钉版解析到仅提供 sdist 的 `2.8.3.post2`**）
  - **重要兼容性验证声明（`AGENTS.md §0.3` / `§1.3`）**：`docker/ftflow-train-gpu.Dockerfile` 基于 `python:3.12-slim`（镜像内缺少 `nvcc`、`g++`、`ninja` 与 CUDA Toolkit 编译头文件），且 PyTorch 2.15 + CUDA 13 组合下官方 `flash-attn==2.8.3` 预编译 wheel 在 PyPI 的可用性及 `bitsandbytes==0.51.0` / `liger-kernel==0.8.6` 与 `llamafactory==0.9.5` 的运行时兼容尚未在真实 GPU 主机实测；ADR 要求在镜像构建说明中显式标注该待验证项，并给出无匹配 wheel 时的明确退路（经 SHA-256 校验的预编译 wheel、带 `nvcc`/`g++`/`ninja` 的多阶段构建，或回退 PyTorch 默认 `sdpa`），防止 CUDA 13 主机构建意外硬失败。

### 决策 3：自动精度 / 4-bit 加载与统一 ModelScope 缓存解析（`REQ-FIX-001`, `REQ-FIX-002`）

- **G1 刻意重复例外声明（`AGENTS.md §4 #8`）**：生成物 `eval.py` 与 `serve/app.py` 必须独立脱离平台运行（禁止 `import ftflow`），因此两份模板各保留一份小巧同口径的精度/量化/缓存辅助函数；测试须对 `eval_mod` 与 `serve_mod` 双模块逐分支同时断言，防止两侧漂移。
- **自动精度与量化决策（`eval.py.tpl` 与 `serve/app.py.tpl` 同口径）**：
  - 设备选择维持 `cuda` > `mps` > `cpu`（保持 `tests/test_eval.py` 字符串断言兼容）。
  - 精度选择：
    - `cuda`：优先读配方 `bf16: true` → `torch.bfloat16`，`fp16: true` → `torch.float16`；否则查 `torch.cuda.is_bf16_supported()`（True 用 `bfloat16`，False 用 `float16`）。
    - `mps`：优先读配方 `bf16` / `fp16`（默认 `float16`）；**严禁启用 4-bit**。
    - `cpu`：固定 `torch.float32`；**严禁启用 4-bit**。
  - 模型加载参数统一使用 `transformers==5.6.0` 的 `dtype=` 关键字参数（不再混用已弃用的 `torch_dtype=`）。
  - 4-bit 加载门控：仅当同时满足 ① `device == "cuda"`、② 配方 `quantization_bit in (4, "4")`、③ `importlib.util.find_spec("bitsandbytes") is not None`、④ 可导入 `transformers.BitsAndBytesConfig` 时启用 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)`，并传 `device_map={"": 0}`；**禁止对 4-bit 基座或挂载后的 `PeftModel` 调用 `.to(device)`**。
  - CUDA QLoRA 缺 `bitsandbytes` 降级：向 `sys.stderr` 打印可读告警后回退 `bf16`/`fp16` 加载，不直接崩溃于 `ImportError`。
  - **严格约束**：生成脚本内禁止 `import accelerate`（G4 会阻断未钉死依赖）；使用 `getattr(torch, ...)` 与惰性属性读取以兼容 `tests/test_eval.py` 的轻量 stub 模块；禁止出现任何 G3 绝对路径字面量（**包括注释中**）；`eval.py.tpl:249` 加载 adapter 前必须显式校验 `if adapter.is_dir() and (adapter / "adapter_config.json").is_file():`（避免把空目录当成有效 adapter）。
- **统一 ModelScope 缓存解析（`models.py`、`eval.py.tpl`、`serve/app.py.tpl`）**：
  - 搜索优先级：① `model_id` 本身是本地目录 → 直返；② 工作区缓存 `<workspace>/cache`（在模板中按 `ROOT.parent.parent / "cache"` 当 `ROOT.parent.name == "projects"` 时生效）；③ `$MODELSCOPE_CACHE`；④ `~/.cache/modelscope`。
  - 目录布局兼容：
    - `models/<Org--Name>/snapshots/<newest>`：优先选择含 `config.json` 的最新子目录；若无含 `config.json` 的子目录，回退到 `snapshots/` 下最新子目录（保留 `tests/test_model_export.py:153` 与 `tests/test_sweep.py:224` 既有行为）。
    - 直放布局 `{hub/models, hub, models, ""}/<Org>/<Name>/config.json`（保留 `tests/test_eval.py:232` 既有行为）。

### 决策 4：推荐写回闭环与漂移双向往返（`REQ-FIX-003`）

- `src/ftflow/core/generator.py:apply_recommendation()` 扩展写回字段（并同步更新第 727 行「`model.id` 不写」的过期 docstring）：
  - `model` 段采用 `{**project.model.model_dump(), "id": choice.model}` 写回（保留既有 `model.source` 及未来扩展字段）。
  - `training.hyperparameters.scheduler` 写为 `hyper.scheduler`，`training.hyperparameters.warmup_ratio` 写为 `hyper.warmup_ratio`。
  - 三项变更均经 `_change()` 记入 `spec_diff.changes`（JSON Pointer 分别为 `/model/id`、`/training/hyperparameters/scheduler`、`/training/hyperparameters/warmup_ratio`），同值重放仍满足幂等（`changes == []`）。
- `generator.SPEC_PARAM_MAP` 新增：
  - `"/training/hyperparameters/scheduler": "lr_scheduler_type"`
  - `"/training/hyperparameters/warmup_ratio": "warmup_ratio"`
- `generator._recipe_values()` 仅当 `"scheduler"` / `"warmup_ratio"` 存在于 `project.training.hyperparameters` 时，才向 `RECIPE_EXTRA` 追加 `lr_scheduler_type: <val>` / `warmup_ratio: <val>`（对旧工程零假漂移）。
- `src/ftflow/core/drift.py` 自动复用 `SPEC_PARAM_MAP`，完成 `detect_drift` 与 `resolve_code_wins` 双向往返（手改 `lr_scheduler_type` / `warmup_ratio` 回写 Spec 后归为 `generated_clean`）。
- **Schema 冻结约束**：不得修改 `src/ftflow/core/spec.py` 的任何 Pydantic 模型或 docstring，确保 `tests/golden/project_schema.json` 逐字节不变。
- 前端配合：`web/src/components/NewProjectModal.tsx` 将表单 `method` 默认值改为 `"auto"`（保持 `CreateProjectMethod = "lora" | "qlora" | "full"`，将 `CreateProjectPayload.method` 放宽为 `CreateProjectMethod | null`，`"auto"` 提交 `method: null` 交由后端 `auto_method=(payload.method is None)` 探测）。

### 决策 5：中文感知 Token 估算与分布驱动长度过滤（`REQ-FIX-004`）

- **纯离线中文感知估算（`src/ftflow/core/profile.py`）**：
  - 定义具名常量：`CJK_CHARS_PER_TOKEN = 1.5`、`ASCII_CHARS_PER_TOKEN = 4.0`、`TOKEN_METHOD = "cjk-aware (estimate)"`；移除已失效常量 `CHARS_PER_TOKEN`（第 32 行）与 `MAX_CHARS`（第 41 行）。
  - 按 Unicode 码点统计 CJK 字符数 `cjk`（覆盖 `\u3400-\u4dbf`、`\u4e00-\u9fff`、`\uf900-\ufaff`、`\u3000-\u303f`、`\uff00-\uffef` 等常用汉字与全角标点区间）与其余字符数 `other`，估算公式为 `math.ceil(cjk / CJK_CHARS_PER_TOKEN + other / ASCII_CHARS_PER_TOKEN)`；空字符串返回 `0`。
  - `profile.json` 顶层与各字段的 `token_method` 同步更新为 `"cjk-aware (estimate)"`。
- **分布驱动 `max_chars`（`profile.py` + `proposals.py` + `build_data.py.tpl`）**：
  - `profile._quality()` 保留 `MIN_CHARS = 4`，新增 `DEFAULT_MAX_CHARS_FLOOR = 8192` 与 `MAX_CHARS_P99_FACTOR = 1.5`：按全部行 `_body_text` 长度计算最近秩 `p99_chars`，输出正整数 `max_chars = max(DEFAULT_MAX_CHARS_FLOOR, math.ceil(p99_chars * MAX_CHARS_P99_FACTOR))`。
  - `src/ftflow/agent/proposals.py` 读取 `quality.get("max_chars")` 时做空值/布尔/非法值守卫（缺失、`bool` 或 `<= 0` 时不强填 `2048`）。
  - `templates/project/build_data.py.tpl:quality_filter()` 仅当显式传入非布尔正整数 `max_chars`（`raw_max is not None and not isinstance(raw_max, bool) and int(raw_max) > 0`）时才按上限过滤；省略、`None`、`bool` 或 `<= 0` 时不做上限截断（杜绝静默丢弃 `> 2048` 字符样本）。

### 决策 6：容器执行口径一致性与缓存挂载（`REQ-FIX-005`）

```mermaid
flowchart LR
    Call["start_detached / execute"] --> Prep["runner.prepare_run(..., options=RunOptions(job_id=job_id))"]
    Prep --> Recipe["write_run_recipe (cache_dir 内映射 /cache/...，其余保留 model.id)"]
    Prep --> Cmd["container.train_command(..., options=ContainerTrainOptions(...))"]
    Cmd --> Podman["podman run --name ftflow-JOB -v CACHE:/cache -e MODELSCOPE_CACHE=/cache -e HF_HOME=/cache/hf"]
    Stop["service.stop_job"] --> Check{"job.kind.endswith('.container')"}
    Check -- "是 (KIND_TRAIN_CONTAINER)" --> PStop["podman stop ftflow-JOB"]
```

*图 1：本地容器训练命名、缓存挂载与停止流（触发：`REQ-FIX-005` / `ADR-0024`）*

- **严守函数参数上限（`AGENTS.md §4 #2`，`<= 5` 参数）**：
  - 在 `src/ftflow/adapters/container.py` 新增冻结数据类 `ContainerTrainOptions(model_source: str = "", cache_dir: Path | None = None, name: str | None = None)`；`train_command(project_dir, recipe_path, image=IMAGE, gpu="", *, options: ContainerTrainOptions | None = None)` 维持 5 个参数与既有位置参数兼容。
  - 在 `src/ftflow/core/runner.py:RunOptions` 上新增字段 `job_id: str | None = None`，`prepare_run()` 保持 5 个参数不变。
- **任务类型标记**：`src/ftflow/core/runner.py` 新增 `KIND_TRAIN_CONTAINER = f"train.{llamafactory.KIND}.container"`：
  - `describe_train()` 在 `settings.mode == "container"` 时返回 `KIND_TRAIN_CONTAINER`；`host` 模式仍返回 `KIND_TRAIN`。
  - `describe_for_kind()` 新增 `KIND_TRAIN_CONTAINER` 分支转发到 `describe_train()`。
  - `src/ftflow/supervisor/worker.py:_argv()` 先判 `if job.kind.endswith(".container"):` 再判 `if job.kind.startswith("train."):`；在 `.container` 分支内遇到 `KIND_TRAIN_CONTAINER` 时，配方按 `candidate = (project_dir / job.run_dir / "recipe.yaml") if job.run_dir else None`（缺失则回退 `llamafactory.recipe_path(project_dir)`）解析并调 `container.train_command()`，不得误走 `build_command()` 或宿主机 `llamafactory.train_argv()`。
- **确定性 `--name ftflow-<job_id>`**：
  - `supervisor/service.py:start_detached()` 与 `runner.py:execute()` 均经 `RunOptions(job_id=job_id)`（保留已有字段）把 `job_id` 传入 `prepare_run()`，保证前后台容器任务均带 `--name` 且不被 `prepare_run()` 覆盖。
  - `src/ftflow/deploy/remote.py:container_train_argv()` 显式在 `"run"` 后注入 `"--name", runner.container_name(job_id)`（`deploy -> core` 符合 `AGENTS.md §3.1` 依赖方向，不引入 `supervisor` 依赖）。
- **缓存挂载与容器内快照路径映射**：
  - `container.train_command()` 消费 `options`：`name` 非空时在 `"run"` 后加入 `"--name", name`；`cache_dir` 非空时加入 `"-v", f"{cache_dir}:/cache"`, `"-e", "MODELSCOPE_CACHE=/cache"`, `"-e", "HF_HOME=/cache/hf"`；追加 `*hub_env(options.model_source)`。
  - 本地容器模式 `runner.write_run_recipe()` 显式处理 `cache_dir is None`（直接保留 `project.model.id`，绝不调 `snapshot.relative_to(None)`）；当 `cache_dir is not None` 且快照位于 `cache_dir` 内时重写为 `f"/cache/{snapshot.relative_to(cache_dir).as_posix()}"`，否则保留原始 `project.model.id`。
  - 注意：`remote.container_train_argv()` 既有挂载约定 `MODELSCOPE_CACHE=/cache/modelscope` 保持不变以保护 `tests/test_remote.py:680`；本地容器挂载 `MODELSCOPE_CACHE=/cache` 与 `models.py` 的 `<workspace>/cache/models/...` 布局严格对齐。

### 决策 7：OOM 扫描扩窗、可执行越界自愈与前端 5 处修复（`REQ-FIX-006`, `REQ-FIX-007`）

```mermaid
stateDiagram-v2
    [*] --> ScanOOM: "日志尾 120 行 diagnose + 既有/远端 error.json"
    ScanOOM --> Whitelist: "命中 OOM_PATTERNS (含 cublas_status_alloc_failed)"
    Whitelist --> AutoHeal: "batch_size / grad_accum / cutoff_len 可降"
    Whitelist --> ApprovalRequired: "白名单耗尽"
    ApprovalRequired --> RankedOptions: "生成非空 options + 默认 fixes"
    RankedOptions --> Decided: "POST heal/decision (ApprovalDecision)"
    Decided --> Applied: "approved=True 且 plan/option 非空 -> 原子写入 + 失败全回滚"
    Decided --> FailClosed: "历史空 plan 且无 option -> 退 EXIT_CONFIG (不空操作)"
```

*图 2：OOM 检测与可执行越界自愈决策流（触发：`REQ-FIX-006` / `ADR-0024`）*

- **OOM 扫描与结构化证据时序（`src/ftflow/supervisor/recovery.py` + `worker.py`）**：
  - `LOG_TAIL_LINES = 120`（由 `8` 扩大至 `120`）。
  - `OOM_PATTERNS` 追加 `"cublas_status_alloc_failed"`。
  - 写盘时序约束：`worker.py:578-584` 仅在 `_run_with_restart()` 返回**之后**才写 `error.json`。因此 `_heal_plan()` 针对当次本地失败必须直接对 120 行日志尾部调用 `llamafactory.diagnose(tail)` 并合并 `detect_oom(tail)`；同时若磁盘上已存在既有/远端回传的 `run_dir / "error.json"`，经 `detect_oom_from_error_report(run_dir)` 读取并去重合并。
- **可执行越界方案（`recovery.py` + `monitor/evaluator.py` + `worker.py`）**：
  - `Fix.before` / `Fix.after` 类型放宽为 `int | float | str`；`RECIPE_KEYS` 仍仅保留 3 个白名单键（确保自动自愈不越界）。
  - 新增不可变数据类 `RecoveryOption(id: str, label: str, description: str, fixes: tuple[Fix, ...], requires_new_run: bool = True)` 与 `ApprovalDecision(approved: bool, actor: str = "human", option_id: str | None = None)`（保证 `decide_approval(run_dir, project_dir, job_id, decision)` 仅 4 个参数，严守 `AGENTS.md §4 #2`）。
  - 从 `plan_fix()` 抽取辅助函数 `_out_of_whitelist_options()`，保证 `plan_fix()` 函数体 `<= 50` 行。
  - 当白名单耗尽（`batch_size == 1` 且 `cutoff_len <= MIN_CUTOFF_LEN`）时，按降显存收益顺序产出非空 `options` 并把首项 `fixes` 作为默认 `Plan.fixes`：
    1. `method` 降级：`full -> lora`（或 `lora -> qlora`）；
    2. `lora.rank` / `lora.alpha` 减半（下限 `rank >= 4`，`alpha` 同比例且 `>= 8`）；
    3. `precision` 降级：`bf16 -> fp16`；
    4. `cutoff_len` 极限压缩：`256 -> 128`（明确：`MIN_CUTOFF_LEN = 256` 仅为**自动自愈**下限，人工审批越界方案允许降至 `128`）。
  - `worker._note_approval()` 将 `options` 写入 `recovery.json` 与 `train.heal.approval_required` 信号；`src/ftflow/supervisor/monitor/evaluator.py:HealApprovalSignal`（`extra="forbid"`）新增 `options: list[dict[str, Any]] = Field(default_factory=list)`，兼容 `tests/test_monitor.py:361` 既有断言。
- **原子多字段写入、类型校验与 fail-closed 审批**：
  - `recovery.decide_approval()` 移除第 479–480 行的强制 `int(...)` 转换，按字段逐一校验类型（拒绝 `bool` 与非预期类型）；若指定 `option_id`，在 `record["options"]` 按 id 选取（找不到退 `EXIT_CONFIG`）；若最终 `fixes` 为空（如历史旧记录无 `plan` 且无 `options`），直接抛 `FtwError(..., code=EXIT_CONFIG)`（fail-closed，严禁空操作并标记 `heal_approved`）。
  - `recovery._apply_to_spec()` 与配方补丁明确语义：
    - `precision`（`bf16 -> fp16`）：**删除** `bf16: true` 并**插入** `fp16: true`（两者互斥）。
    - `method`（`full -> lora`）：在配方中**插入** `lora_rank`、`lora_alpha` 与 `lora_target: all`，并在 `project.yaml` 填充 `raw["training"]["steps"][0]["lora"]`；`lora -> qlora` 写入 `quantization_bit: 4`。
    - `_assert_recipe_values()` 按键严格回读校验：`bf16`/`fp16` 校验 `bool`，已删除键校验缺失或 `None`，`finetuning_type` 校验 `str`，数值键校验非 `bool` 的 `int`；任一失败则整体回滚 `project.yaml` 与全部配方文件至原文。
  - `src/ftflow/api/routes_ops.py:HealDecisionRequest` 新增 `option_id: str | None = None`；构造 `request_fingerprint` 时，**仅当 `payload.option_id is not None` 才纳入 `option_id` 键**，保证旧请求 `{"approved": True}` 的指纹与 `tests/test_api_ops.py:303` 完全一致。
- **前端 5 处定点修复（`web/src/`）**：
  1. `web/src/lib/api.ts` 与 `web/src/components/NewProjectModal.tsx`：保持 `CreateProjectMethod = "lora" | "qlora" | "full"`，将 `CreateProjectPayload.method` 放宽为 `CreateProjectMethod | null`；弹窗状态默认值改为 `"auto"`（提交 `method: null`）。
  2. `web/src/components/ChatView.tsx`：新建会话返回后若 `result.conversation.state` 处于终态（如 `"failed"`），立即调用 `getConversation(token, result.conversation.id, 0)` 拉取含服务端错误消息在内的完整 `messages` 与 `approvals`，防止跳过 SSE 后丢报错。
  3. `web/src/components/RecommendCard.tsx`：备选方案与提示改用中性列表/提示样式（如 `.warn-list` / `.banner`），成功 diff 改用成功/中性样式（如 `.ok-banner` 或中性清单），不再误用红色 `.errors`。
  4. `web/src/components/PlaygroundPanel.tsx`：移除 `setPhase((prev) => ...)` 回调内混入的 `setLastActivityAt(null)` 与 `onStatusChangeRef.current?.(false)` 副作用（移到纯状态计算之后）；手动刷新（`silent === false`）且后端返回 `running === false` 时允许从 `starting` 回落至 `stopped`。
  5. `web/src/components/EditConfirmCard.tsx`：合并两个重复调用 `onConfirm(draft)` 的按钮为单一确认按钮 `确认并校验保存`（保留 `拒绝` 按钮），并同步更新第 161 行的过期文案。
  6. 新增纯零依赖 helper `web/src/lib/m1a_fixes.ts`（**严禁 import `./chat` 或 `./api`**，避免无扩展名 ESM 导入在 `node` 下报 `ERR_MODULE_NOT_FOUND`）与自检脚本 `web/scripts/check_m1a_fixes.mjs`（沿用 `node web/scripts/check_chart.mjs` 模式）。

## 被否方案

- **在 `pyproject.toml` 引入 `packaging` 依赖解析 PEP 508 marker**：控制面 `uv.lock` 会发生依赖变更（触碰 `AGENTS.md §2.1 #4` / `§2.6 R4`），且本平台 G4 仅需精确锁版本 `==` + 常见环境标记文法，纯标准库递归下降解析器约 60 行即可覆盖且零新依赖。
- **在 `eval.py.tpl` / `serve/app.py.tpl` 引入 `accelerate`**：会迫使 G4 新增 `accelerate` 版本锁定并扩大独立工程基础依赖；单卡 QLoRA 4-bit 推理传 `device_map={"": 0}` 实测依赖 `transformers` + `bitsandbytes` 即可，不显式 `import accelerate`。
- **把 `.cache/train-venv` 一并迁到 `cache/train-venv`**：混淆「隔离虚拟环境」与「模型/数据集下载缓存」，且会破坏已部署环境的 venv 探测与 `tests/test_llamafactory.py` / `tests/test_jobs.py`。
- **将 `flash-attn` 放任不钉版本安装**：PyPI 最新 `flash-attn==2.8.3.post2` 仅含源码包（sdist），在无 `nvcc` 的 `python:3.12-slim` 中必然构建失败；钉死 `2.8.3` 并明确 GPU 宿主核验边界才可控。
- **白名单耗尽时由 Supervisor 直接自动改 `method` / `precision`**：违反 `AGENTS.md §3.5 #5` 与 `§2.6 R4`；越界字段必须由人工在审批卡选中并确认。

## 后果与回滚

- **正面后果**：打通 QLoRA 训后 4-bit 评测/试聊、离线缓存复用、推荐参数完整落盘、中文不截断、容器无残留停止、OOM 可执行越界恢复与 5 处 Web UI 交互断点，为 M1-B/C 新功能扫清底座障碍。
- **兼容性影响**：
  - `templates/project/` 改动会改变 `template_hash()`；存量生成工程在 `ftflow verify` 中仅产生 `note` 提示而不阻断（见 `tests/test_verify.py:149`）。
  - `profile.json` 的 `token_method` 变为 `"cjk-aware (estimate)"`，同步更新 `tests/test_agent.py`。
  - `runner.KIND_TRAIN_CONTAINER` 为新常量；`host` 模式 `KIND_TRAIN` 保持不变。
  - `tests/golden/project_schema.json`、`pyproject.toml`、`uv.lock`、`web/pnpm-lock.yaml` 保持零变更。
- **风险与待验证项**：`docker/ftflow-train-gpu.Dockerfile` 的 `bitsandbytes==0.51.0` + `liger-kernel==0.8.6` + `flash-attn==2.8.3` 在 PyTorch 2.15 + CUDA 13 下的 Linux GPU 构建与 10 步真机冒烟需在有 NVIDIA 卡的 Linux 宿主执行验证。
- **回滚**：每项变更拆分为独立可提交任务（Tasks 1–7），单任务回归直接 `git revert <commit>`；生成物模板改动不会自动覆盖存量工程手改文件。

## 验收判据（GWT）

1. **`REQ-FIX-001`**：Given 含 `bitsandbytes==0.51.0; sys_platform == "linux"` 的工程，When 运行 `ftflow verify --standalone`，Then G4 放行合法标记并拒绝非法标记/非 `==` 范围；When 在 CUDA 桩与 CPU/MPS 桩下加载 `eval.py` 与 `serve/app.py`，Then 仅 CUDA + QLoRA + `bitsandbytes` 可用时启用 4-bit（无 `.to(device)`），MPS/CPU 绝不启用 4-bit。
2. **`REQ-FIX-002`**：Given 权重位于 `<workspace>/cache/models/<Org--Name>/snapshots/<rev>/config.json`，When 断网调用 `models.resolve_snapshot`、`eval._resolve_model_path`、`serve._resolve_model_path`，Then 三处均返回同一本地快照路径；无 `config.json` 的 `snapshots/master` 仍回退命中。
3. **`REQ-FIX-003`**：Given `POST /api/projects`（默认 `auto` 传 `method: null`）及 `apply_recommendation`，Then `project.yaml` 写入 `model.id`、`scheduler`、`warmup_ratio` 且保留 `model.source`，`drift.detect_drift` 零漂移且手改 `lr_scheduler_type`/`warmup_ratio` 可经 `code_wins` 往返。
4. **`REQ-FIX-004`**：Given 含中文长样本（> 2048 字符），When 运行 `profile.generate_profile` 与 `build_data.quality_filter`，Then `token_method == "cjk-aware (estimate)"`、中文估算值大于 `chars/4`、`max_chars >= 8192` 且省略 `max_chars` 时不丢弃样本。
5. **`REQ-FIX-005`**：Given `runtime.mode: container` 本地/远端训练，When 构造运行命令，Then 本地返回 `KIND_TRAIN_CONTAINER`、前后台与远端均含 `--name ftflow-<job_id>`、本地挂载 `-v <cache_dir>:/cache` 且快照路径映射进 `/cache/...`。
6. **`REQ-FIX-006`**：Given OOM 出现在日志倒数第 25 行或 `error.json` 中，且 `batch_size=1, cutoff_len=256`，When 执行 `worker._heal_plan` 与 `recovery.plan_fix`，Then 准确识别 OOM、生成非空 `options` 与默认 `fixes`；批准时原子写入并在注入故障时全回滚；空历史计划拒绝执行（退码 2）。
7. **`REQ-FIX-007`**：Given 缺缓存目录的新 workspace、首次即 `failed` 的会话、含备选与 diff 的推荐卡、`starting` 状态下后端已停止的 Playground、编辑确认卡，When 分别执行 `doctor` 与前端校验，Then `doctor` 指向 `cache/`（非 workspace 时 `auto_fixable=False`），`ChatView` 显示报错，`RecommendCard` 无误红 `.errors`，`PlaygroundPanel` 手动刷新回落 `stopped`，`EditConfirmCard` 仅保留一个确认按钮。
