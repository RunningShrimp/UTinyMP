# Changelog

All notable changes to `model_train_framework` (`ftflow`, version `0.1.0（未打 tag）`) are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); every commit SHA, merge commit, and PR status below is verified against `main`.

## [Unreleased] — `0.1.0（未打 tag）`

### Wave 27 — `llama.cpp b13801` 转换包内置、扁平 MLX OOM 自愈、跨国同步加固与守护进程多引擎路由（2027-01-02）

- **代码变更（分支 `feat/wave27-gguf-bundle-and-multi-engine-hardening`，基线 `1ab2ae6`，未提交）**：
  - **`llama.cpp b13801` 源码转换包内置**：`src/ftflow/core/llama_cpp.py`（`814` 行）将 `CONVERT_SCRIPT_URL` 钉至 `https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13801.tar.gz`（`CONVERT_SCRIPT_SHA256 = 2c68ea8fad33737e4bb2a857bad4309f1ec072fd55b8a5137f2ae5bd3dbbcd57`，`codeload.github.com` 重定向），设 `MAX_SCRIPT_BYTES = 96 MiB` 与 `MAX_SOURCE_ARCHIVE_MEMBERS = 16384`；fail-closed 选择性解压 `convert_hf_to_gguf.py` + `conversion/` + `gguf-py/`（零软链）；`probe_status` 新增 `conversion_bundle_available` 与转换包感知的 `gguf_python_available` 并更新模块文档。
  - **开箱 `b13801` 转换包实测（零 GPU、零手动下载、零 PyPI `gguf`）**：`install_llama_cpp` 耗时 `9.35s`（`conversion/` `142` 文件、`gguf-py/` `29` 文件、`0` 软链、`installed=true`、`gguf_python_available=true`、`conversion_bundle_available=true`、`host_pypi_gguf_present=false`）；临时 venv（`torch 2.16.0+cpu`、`transformers 5.27.1`、`pypi_gguf=false`）将 `Qwen2ForCausalLM` 转为 `model-f16.gguf`（`25,547,104` B，`GGUF`，`9.98s`）→ 未设 `LD_LIBRARY_PATH` 执行 `llama-imatrix`（`14,656` B，`1.16s`）→ `model-q4_k_m.gguf`（`16,328,736` B，`GGUF`，压缩比 `0.6392`，`0.46s`），总计 `52.38s`。
  - **扁平 MLX 与 TRL OOM 自愈**：`src/ftflow/adapters/mlx.py`（`645` 行）、`src/ftflow/supervisor/_recovery_plan.py`（`861` 行）与 `src/ftflow/supervisor/recovery.py`（`946` 行）为 `mlx.render_standalone_recipe` 增加可选 `grad_accumulation_steps` / `max_seq_length`；新增 `"flat_mlx"` 分类、修补与浮点容差回读（`lora_parameters.rank` 与重算 `scale`）；`_TRL_INSERTABLE` 补入 `"bf16"` / `"fp16"`（Apple Silicon MLX 真机仍待验证）。
  - **跨国产物同步过滤与超时加固**：新增 `src/ftflow/deploy/_remote_sync.py`（`258` 行）并更新 `src/ftflow/deploy/_remote_probe.py`（`883` 行）：`SYNC_EXTRA_TIMEOUT = 600`（默认 `SYNC_PATHS` 保留 `INSTALL_TIMEOUT = 180`），校验 `FTFLOW_REMOTE_SYNC_TIMEOUT_S`（`10..7200`，非法退 `EXIT_CONFIG`），对全部 `extra` `artifacts/adapters/*` 路径执行 `paths.assert_no_symlink_chain`、排除 `checkpoint-*` 的临时暂存目录与 `shutil.copy2` 前 `S_ISREG` 检查，并保留 `_fetch_one_artifact` 转发门面（本轮未开云卡，跨境实测待下次云卡任务）。
  - **守护进程拆分与多引擎路由**：从 `src/ftflow/supervisor/worker.py`（`808` 行）无环拆出 `src/ftflow/supervisor/_worker_helpers.py`（`269` 行）并显式重导出（保留 monkeypatch 兼容）；`worker._argv` 与 `worker._heal_plan` 接入 `_engine_for_project`（文档更新为 `adapter.diagnose`）。
  - **`unsloth_trl` 参数校验收紧**：`src/ftflow/adapters/unsloth_trl.py`（`935` 行）拒绝 `"-"` `reward_funcs` 条目，在早返回前透传显式非 `None` 的 `generation_batch_size` / `steps_per_generation`，并将判断收紧为 `is not None` 使显式 YAML `null` 落入 LCM 自动取整。
- **CI 基线（全部退出码 `0`）**：
  - pytest `135` 文件三片 `704+1060+1090 = 2854 passed, 0 failed, 1 skipped`；`FTFLOW_CONTAINER=1 uv run pytest tests/test_container.py` `16 passed in 4.02s`（`0 skipped`）。
  - Web：Vitest `23` 文件 `175 passed`；主包 `index-BLhOfROa.js` `311.73 kB`（`gzip 96.59 kB`）；`index-BEB7NWnS.css` `93.70 kB`；`check_hygiene.test.mjs` `6 passed`（`0 skipped`）。
  - Rust：`ftflow-desktop-core` `cargo test --locked` `18 passed`；`local_ci.sh act desktop-core` `Job succeeded`（`18 passed`）。
  - 静态与构建：`ruff check .`、`mypy`（`169` + `3` 源文件）、`scripts/fitness_check.sh`、`uv build`（`ftflow-0.1.0-py3-none-any.whl`）均退出码 `0`；`TODO(` 零命中；未启动云卡（CompShare 列表仅保留 `uhost-1zgwhus19t0j` `Stopped`）。

### Wave 26 — 六层全量测试矩阵、真机 SFT/DPO/GRPO-DAPO 与端到端 bug 收口（`c10db1f`，merge `1ab2ae6`，2027-01-02）

- **定位并修复的 8 项缺陷**：
  1. **CPU 容器 GPU 透传误报**：`data.build.container` 传入 GPU `"all"` 触发 CDI `exit=125`（修复：`src/ftflow/core/_runner_runtime.py`、`src/ftflow/supervisor/worker.py`）。
  2. **`unsloth_trl` 多引擎缺口**：补齐 GRPO `reward_funcs` 与 `generation_batch_size` LCM 对齐；`export_command` 与 `remote_export.py` 改为真实 FP16 `transformers`+`peft` merge（移除 `unsloth.__main__`）；`_latest_processed_dataset_dir` 补 ASCII 数字与软链守卫；加固 `train.py.tpl` 顶层解析；`_runtime.py.tpl` 补多引擎回退、`load_in_4bit` 与 ModelScope 回退；打通 `core/ports.py`、`runner.py`、`_runner_runtime.py`、`_runner_metrics.py` 引擎路由并在 `write_run_recipe` 补 `assert_no_symlink_chain`。
  3. **`ftflow retry` 误退 `7`**：`runner._resume_plan` 对比前改用 `prepare_run_recipe` 编译原始配方后再 diff。
  4. **Web `/mcp` 审批深链跳转错误**：`/?view=chat&conversation=conv-...` 此前落回 `HomeView`（修复：`web/src/App.tsx`、`web/src/app/AppActiveView.tsx`、`web/src/components/ChatView.tsx`）。
  5. **远端 GRPO 与服务依赖缺失**：`_remote_probe.py` 的 `SYNC_PATHS` 补齐 `"graders"`；`_remote_venv.py` 的 `UNSLOTH_TRL_MANAGED_VENV_PACKAGES` 补齐 `serve/app.py` 所需的 `fastapi==0.162.0` 与 `uvicorn==0.54.0`。
  6. **多引擎 OOM 自愈配方修补**：`supervisor/recovery.py` 与 `_recovery_plan.py` 支持结构化（`unsloth_trl` / 结构化 `mlx_lora`）与编译后 TRL 配方修补（含缺失 `batch_size`/`grad_accum`/`cutoff_len` 插入与 flow dict 展开）。
  7. **`llama.cpp` 官方包 SONAME 软链拒收**：`core/llama_cpp.py` `_extract_tar_gz` 此前拒绝 `llama-b13801-bin-ubuntu-x64.tar.gz` 内全部 10 个同目录 SONAME 软链（修复：严格校验后物化为非软链普通文件副本，限深度 `<= 8` 并保留环路/炸弹守卫）。
  8. **测试卫生问题**：隔离 `tests/test_multi_engine_standalone.py` HF 缓存；消除 `tests/test_planner_execute.py` 硬编码 `2026-12-31` 过期时间炸弹。
- **如实记录的 3 项未关闭后续事项（未宣称已修复）**：
  - `llama.cpp b13801` 的 `convert_hf_to_gguf.py` 依赖同级 `conversion/` 与 `gguf-py/` 目录（PyPI `gguf==0.19.0` 缺失 `MODEL_TENSOR.ATTN_QKV_GATE`）；`llama_cpp.py` 的单文件 `CONVERT_SCRIPT_URL` 尚未携带这两个目录。
  - `mlx.render_recipe` 当前输出扁平键而不含 `hyperparameters:` 包裹层（结构化 OOM 修补适用于 `unsloth_trl.yaml` / 结构化配方；真实 Apple Silicon MLX 待硬件验证）。
  - 远端 `eval.py` 跨境 US→CN `scp` 重传 `17.6 MB` adapter 在 `180s` 超时（RTX 3080 Ti 机内 run dir 下 `job-w26-eval-r1` 退出码 `0`）。
- **六层实测证据（脱敏，无公网 IP / 密钥 / 密码）**：
  - **Layer 1 容器**：`ftflow-runtime:0.1`，`FTFLOW_CONTAINER=1 uv run pytest tests/test_container.py` **`16 passed in 2.33s`（`0 skipped`）**，`ftflow run demo --container` `exit=0`。
  - **Layer 2 本机矩阵（`14/14 passed`）**：数据/G1–G6/pre-commit/归档、数据 Agent R4、蒸馏缓存、`unsloth_trl` 指标/retry/OOM 自愈、`daemon kill -9` 重接管、localhost `sshd` 故障注入（`unpinned=18`、`tamper=18`、`offline_lt60=raise13`、`lost_ge60=return13`、`concurrent=17`、`collect=0`、`stop=ok`）、官方 `llama.cpp b13801` SHA-256 安装（10 SONAME 软链物化为普通文件，磁盘 0 软链）、v2.0 离线 CLI 与 `-I -S` `python_sandbox`。
  - **Layer 3 Web / MCP / 浏览器**：`/api` RFC 9457 `401`/`400`、`Idempotency-Key` `202`→`200`、SSE `done`、`/mcp` 9 工具 JSON-RPC 2.0 与 L3 审批卡；浏览器 GUI 端到端走通 `HomeView` / `WorkspaceView` / `PlaygroundView` / `Doctor` / `Settings` / `TargetsPanel`（捕获并修复深链缺陷，Vitest 验证）。
  - **Layer 4 CompShare RTX 3080 Ti 真机**（`cn-wlcb-01`，驱动 `595.80`，系统 `torch 2.7.1+cu126 / cuda 12.6`；临时实例 `uhost-1zmgmhjvefrk` 已停止并删除，列表仅保留既有 `uhost-1zgwhus19t0j` `Stopped`）：
    - `sft-proj` QLoRA `exp-002`（`job-20270102-005218-06cd`）：`exit_code=0`，`unpinned_exit=18`，`17,640,808` B，`vram_mib=1308`，loss `4.293→3.108→2.519→2.152`，`mean_token_accuracy` `0.3333→0.612`。
    - `dpo-proj` QLoRA `exp-001`（`job-20270102-005637-9d8c`）：`exit_code=0`，`141s`，`17,640,808` B，`vram_mib=1314`，loss `0.6931→0.02513→0.002579`，`rewards/margins` `0→3.671→5.961`。
    - `grpo-proj` GRPO-DAPO `exp-001`（`job-20270102-005858-cecf`）：`exit_code=0`，`167s`，`35,237,104` B，`vram_mib=1358`，自定义 `graders/keyword_reward.py:reward_func` 同步并执行，`reward=1.0`，`entropy` `2.456→4.58`（注：一致关键词奖励导致 `frac_reward_zero_std=1`、`loss=0`）。
    - `job-w26-eval-r1` 在 RTX 3080 Ti 机内退出码 `0`（因运行于 `r1_job_id` workdir，本地 `fetch_artifacts` 未收得 `evaluation.json`）。
  - **本机 CPU 复核（使用上述 GPU 训练所得 `exp-002` adapter，非远端 GPU 执行）**：
    - `eval.py`：`base loss=2.8246 / ppl=16.8544 / char_f1=0.1993` → `finetuned loss=1.2779 / ppl=3.5891 / char_f1=0.7033`（`Δloss=-1.5467`，`Δchar_f1=+0.504`）；2 轮 `Safe-AutoResearch`（`ar-33707bf68e79`，`stopped_budget`，`best_round=1`，`best_metric_value=1.2779`）。
    - `unsloth_trl.export_command` FP16 merge：`model.safetensors` `988,097,536` B；`llama.cpp b13801`（临时目录补齐 `conversion/` + `gguf-py/` 后）：`model-f16.gguf`（`994,156,512` B）→ `imatrix.dat`（`2,039,008` B）→ `model-q4_k_m.gguf`（`397,813,408` B，压缩比 `0.4002`，魔数校验通过）；`serve/app.py` `/health` 与 `/v1/chat/completions` 返回 `200`。
  - **Layer 5 CI**：`local_ci.sh host`（Web 主包 `index-BLhOfROa.js` `311.73 kB`，Vitest `23` 文件 `175 passed`，`check_hygiene.mjs` + `6/6`，Rust `18 passed`，`ruff`/`mypy`/`fitness_check.sh`/`uv build` 退出码 `0`，pytest 三片 `702+1059+1089 = 2850 passed, 0 failed, 1 skipped`）；`FTFLOW_CONTAINER=1` `16 passed, 0 skipped`；`local_ci.sh act desktop-core` `Job succeeded`（`18 passed`）。

### Wave 25-GPU — M5 `unsloth_trl` 真机 GPU 修复、CompShare RTX 3080 Ti LoRA/QLoRA 闭环与测试基线（`8570461`，merge `14e8818`，2026-12-30）

- **依赖钉死与 CLI/配方编译修复**：
  - `src/ftflow/adapters/unsloth_trl.py`（`834` 行）与 `src/ftflow/deploy/_remote_venv.py`（`627` 行）：仅对 `unsloth_trl` 升级 `unsloth==2026.12.18`（修复 `unsloth==2026.12.1` PyPI `ResolutionImpossible`）与 `peft==0.22.0`（修复 `peft==0.18.1` 与 `torchao==0.18.0` 的 `LinearActivationQuantizedTensor` `ImportError`；`llamafactory.py` 与 `mlx.py` 维持 `peft==0.18.1`，因 `llamafactory==0.9.5` 钉死 `peft<=0.18.1,>=0.18.0`）。
  - `src/ftflow/adapters/unsloth_trl.py`：入口改为 `-m trl.scripts.<task> --config`（TRL `1.20.0` 无 `trl.__main__`）；新增 `_recipe_task_or_none` 回退与 `prepare_run_recipe` 将结构化 `recipes/unsloth_trl.yaml` 编译为扁平 `TrlParser` 字典（`all_linear`→`all-linear`，按数值排序键 `(1, int(suffix))` 优先于非数值 `(0, entry.name)` 自动选取含 `train.jsonl` 的最新 `datasets/processed/v*`，尊重 `--method` 的 `finetuning_type`/`quantization_bit` 覆盖，剥离非 TRL 元数据键）。
  - `src/ftflow/core/_runner_runtime.py`（`694` 行）与 `src/ftflow/core/runner.py`（`704` 行）：新增 `_engine_for_project(project_dir)`（`core/` 零引擎字面量），接入 `write_run_recipe`（可调用时触发 `adapter.prepare_run_recipe`）、`_train_argv` 与 `_effective_method`。
  - `templates/project/train/train.py.tpl`（`136` 行，纯标准库，符合 G1–G6）：新增 `_extract_model_name_or_path` 与 `_maybe_resolve_modelscope_model`，在 `USE_MODELSCOPE_HUB == "1"` 且 `ENGINE_BIN == "python"` 且 `not args.dry_run` 时惰性调用 `importlib.import_module("modelscope").snapshot_download` 并追加 `--model_name_or_path <local_path>`。
  - **安全与 UI 加固**：`src/ftflow/supervisor/recovery.py`（`933` 行）在 `_patch_recipes` 对工程配方与 `run_dir / "recipe.yaml"` 补齐 `paths.assert_no_symlink_chain`；`src/ftflow/agent/_tools_extensions.py`（`610` 行）在 `_runtime_plan_options` 透传 `training_backend`；`web/src/app/AppActiveView.tsx`（`303` 行）将 `selected`（工作区另含 `isSimple`）纳入 `workspace`/`playground` 的 `LabErrorBoundary` `resetKey`。
  - **测试同步**：更新 `tests/test_multi_engine_standalone.py`（`589` 行）、`tests/test_multi_engine_adapters.py`（`-m trl.scripts.grpo`）、`tests/test_remote.py`（`UNSLOTH_TRL_MANAGED_VENV_PACKAGES` 对等断言）、`tests/test_recovery.py`、`tests/test_agent_data_tools.py`、`tests/test_dispatch.py`（生成 `recipes/unsloth_trl.yaml` 夹具）与 `web/src/app/app.test.tsx`。
- **CompShare RTX 3080 Ti 真机验证证据（2026-12-30，`cn-wlcb-01`，`compshareImage-1fc6svimuctd`，驱动 `595.80`；测后临时实例均已删除）**：
  - **Round 1 诊断**（`uhost-1zizpu8w5bpp`，已删）：验证主机指纹钉死（退 `18` → `--accept-new-host-key`）、agent 部署、清华源 + SSH keepalive 冷启 `/root/.ftflow/venv-unsloth_trl`、`managed_venv_pythons.unsloth_trl` 持久化、`TrlParser` 扁平 YAML、ModelScope 拉取、`datasets/processed/v001`（`14/1/1`）、`290/290` 权重加载（`peak 2184 MiB`），并定位 `peft==0.18.1` 与 `torchao==0.18.0` `ImportError`。
  - **SSH 脚本探测**（`uhost-1zj16ytpc21c`、`uhost-1zj1a8lczz8o`，均已删）：定位 `compshare --json instance ssh --print` 需全局 `--show-sensitive` 与 `--no-wait`。
  - **Round 2 PASS**（`uhost-1zj1u9ons4om`，已停止并永久删除；收尾列表仅保留既有 `uhost-1zgwhus19t0j` `Stopped`）：
    - 托管 venv 版本：`torch 2.16.0+cu132`、`cuda 13.2`、`unsloth 2026.12.18`、`trl 1.20.0`、`transformers 5.6.0`、`peft 0.22.0`、`bitsandbytes 0.51.0`、`modelscope 1.40.2`、`torchao 0.18.0`；未钉指纹 `exit=18`，钉指纹部署 `ok=true`（`unit=nohup`），`managed_venv_pythons.unsloth_trl=/root/.ftflow/venv-unsloth_trl/bin/python`。
    - **`exp-002`（SFT LoRA，`max_steps=4`，`Qwen/Qwen2.5-0.5B-Instruct`，冷启 `venv-unsloth_trl`）**：`exit_code=0`，`duration_s=131.153`，`nvidia-smi` `peak_mib=2534`，回收 7 个 adapter 文件（含 `adapter_model.safetensors` `35,237,104` B、`adapter_config.json` `1,266` B）。
    - **`exp-003`（SFT QLoRA 4-bit，`--method qlora`，`load_in_4bit: true`，热复用 `venv-unsloth_trl`）**：`exit_code=0`，`duration_s=31.395`，`nvidia-smi` `peak_mib=1322`，回收 7 个 adapter 文件（含 `adapter_model.safetensors` `17,640,808` B、`adapter_config.json` `1,266` B）。
    - **已知记录局限**：临时报告脚本按工程目录而非工作区根目录解析 `summary.log_path`，导致 `m5_compshare_3080ti_unsloth_trl_pass_report.json` 中 `metric_rows`/`log_tail` 为空，未记录 loss 数值。
  - **仍待真机验证**：CUDA `unsloth_trl` DAPO/FP8/NVFP4/QAT、Apple Silicon `mlx-lm`/`mlx-vlm` `--dequantize` fuse、`llama-imatrix` 与 `mmproj` 双文件 GGUF。
- **CI 基线（`local_ci.sh host` + `test_dispatch.py` 复跑）**：pytest `135` 文件 `2835 passed, 0 failed, 1 skipped`（三片 `691+1086+1058`；`test_dispatch.py` 修复夹具后 `48 passed`；容器测试 `tests/test_container.py:91` 需 `FTFLOW_CONTAINER=1`）；Vitest `23` 文件 `173 passed`；主包 `310.91 kB`（35 分包均 `<500 kB`，0 告警），编译 CSS SHA-256 `08ff1e077299609fa80f82ffcbc2ce6c5574f7a22ad79026d72460c86386f2ab`；`check_hygiene.test.mjs` `6 passed`；Rust `ftflow-desktop-core` `18 passed`；`ruff`、`mypy`（167 文件）、`scripts/fitness_check.sh`、`uv build` 全部退出码 `0`。

### Wave 24 — 多引擎配方统一解析、远端导出/试聊分引擎 venv 与 Web 懒加载错误边界（`cd7c20a`，merge `d38add2`，2026-12-30）

- **Web 懒加载错误边界与回退复用**：新增全局与懒路由/弹窗 `LabErrorBoundary`（支持自定义提示、手动重试与 `resetKey` 自动复位）并单点复用 `LAZY_FALLBACK`，收口 Wave 23 Reviewer 2 全部 2 项 Minor。
- **远端导出/试聊分引擎 venv 与校验收口**：`src/ftflow/core/runtime_plan.py`、`src/ftflow/deploy/_remote_venv.py`、`src/ftflow/deploy/remote_export.py` 与 `src/ftflow/deploy/remote_playground.py` 打通分引擎 `managed_venv_pythons` 解析、已有默认 venv 场景的系统 CUDA torch 复用透传及 `record_managed_venv_python` 引擎校验，收口 Wave 23 Reviewer 1 全部 3 项 Minor。
- **多引擎配方统一解析与遗留 TODO 清零**：`src/ftflow/core/ports.py` 新增 `is_safe_recipe_relpath` / `recipe_relpath_for_backend` / `active_recipe_relpaths` / `project_backend_from_yaml`，统一 `verify` / `drift` / `recovery` / `_tools_extensions` 多引擎配方路径解析（`drift.py` 避免非 LLaMA-Factory 衍生键误报），清零仓库最后一条 `TODO(phase-3)`。

### Wave 23 — Web 主包 `< 500 kB` 拆分、M5 `unsloth_trl` 远端托管 venv 与 Wave 22 Minor 收口（`fa1b267`，merge `3302c46`，2026-12-30）

- **Web 主包 `< 500 kB` 拆分**：通过路由与面板 `React.lazy` 拆分消除 Vite `> 500 kB` 分包告警（`HomeView` 保持同步加载），并清理 `web/src/styles/07c-chat-assistant-cards.css` 末尾空行（编译 CSS SHA-256 字节级一致）。
- **M5 `unsloth_trl` 引擎感知远端 `managed_venv` 与安全收口**：`src/ftflow/core/runtime_plan.py` 透传 `training_backend`，`src/ftflow/deploy/_remote_venv.py` 支持独立 `$HOME/.ftflow/venv-unsloth_trl`、`UNSLOTH_TRL_MANAGED_VENV_PACKAGES` 与 `managed_venv_pythons`（`mlx` fail-closed），`src/ftflow/deploy/dispatch.py` 注入 `FTFLOW_UNSLOTH_PYTHON`；同步收口 `sidecar_http.rs` 常量可见性与 `_remotes_lock` `O_NOFOLLOW`。
- **测试与验收手册同步**：收口 `tests/test_xplat_runtime.py` 全部 3 项 wheel 资产对等断言，并在 `scripts/acceptance_preflight.py` 与 `docs/guide/hardware-desktop-acceptance.md` 同步 CompShare 实测状态与只读 `compshare` / `COMPSHARE_*` 布尔存在性探测。

### Wave 22 — 全仓多语言 `< 1,000` 行硬棘轮（CSS + Rust）、CI 对等回归与 remotes 写锁加固（`84ebe59`，merge `f482ce7`，2026-12-30）

- **Rust 拆分与硬棘轮**：将 `desktop/crates/ftflow-desktop-core/src/sidecar.rs` 拆分为 `sidecar.rs` + `sidecar_http.rs` + `sidecar_json.rs`（保留公开 API，`RUSTFLAGS="-D warnings"` 零警告），并在 `scripts/fitness_check.sh` 新增 `desktop/**/*.rs` `< 1,000` 行硬棘轮（排除 `target/`，零白名单）。
- **CSS 拆分与零豁免棘轮**：将 `web/src/styles/07-eval-playground-export.css` 按段拆分为 `07-eval-playground-export.css` + `07b-hub-datasets.css` + `07c-chat-assistant-cards.css`（编译产物字节级一致），并移除 `web/scripts/check_hygiene.mjs` 的 CSS 豁免（`web/src/**/*.{ts,tsx,css}` 零 CSS 豁免，白名单仅 `web/src/lib/api.generated.ts`）。
- **`state/remotes.json` 并发写锁加固**：在 `src/ftflow/deploy/_remote_venv.py` 新增阻塞式叶子锁 `_remotes_lock`（`platform_ops.lock_fd`，防多目标并发写 `state/remotes.json` 丢失更新或误退 17），补齐单测。
- **CI 对等回归守卫**：在 `tests/test_xplat_runtime.py` 新增 `test_ci_workflow_parity_with_local_ci`，守卫 `.github/workflows/ci.yml` 与 `scripts/local_ci.sh` 关键门禁对齐。

### Wave 21-GPU — 云卡 `managed_venv` 与 M3-C 加固及 CompShare RTX 3080 Ti 真机闭环（`407e48d`，merge `21941e3`，2026-12-30）

- **4 项云卡 `managed_venv` / M3-C 修复**：
  - `src/ftflow/core/runtime_plan.py`：兼容系统 CUDA `torch`（`[2.6, 3.0)`，收紧 `_TORCH_VERSION_RE`）时启用 `reuse_system_torch`。
  - `src/ftflow/deploy/_remote_venv.py`：加入 SSH keepalive（`ServerAliveInterval=30`、`ServerAliveCountMax=10`、`TCPKeepAlive=yes`，保持 `argv[:5]`）、校验 `FTFLOW_REMOTE_PIP_INDEX_URL`（仅允许 `https`，拒 userinfo/shell/控制字符）、`--system-site-packages` + fail-closed CUDA `>= 2.6` 校验，以及 `record_managed_venv_python` 原子写入顶层 `state/remotes.json`（`mode=0o600`）。
  - `src/ftflow/deploy/dispatch.py`：bootstrap 完成后持久化 `managed_venv_python`。
  - `src/ftflow/deploy/remote_export.py` 与 `src/ftflow/deploy/remote_playground.py`：优先使用已 strip 的 `managed_venv_python`，默认 `model.source` 对齐 `"modelscope"`，透传 `USE_MODELSCOPE_HUB=1` 与 `PATH_PREFIX`（导出端同时设置 `WANDB_DISABLED` / `TOKENIZERS_PARALLELISM`）。
- **CompShare RTX 3080 Ti 真机 M3-A/B/C 全链路实测通过**（`uhost-1zisbj1puhac`，`cn-wlcb-01`，`cuda126_torch271_py312`，`Driver 595.80 / CUDA 13.2`，`torch 2.7.1+cu126`，`managed_venv` 复用系统 torch + 清华源；测后临时实例已永久删除）：
  - **M3-A**：`target test` 退 `18`（`SHA256:`）→ `--accept-new-host-key` 退 `0` → `deploy`（`nohup`，`build == local_build == 088b529c4ea0461c`，`drift: false`）→ `reuse_system_torch: true`。
  - **M3-B**：SSH keepalive 保持 `483s`；`managed_venv_python` 持久化为 `/root/.ftflow/venv/bin/python`；detached LoRA `job-20261230-110442-2a40`（`exit=0`，`steps=6`，`epoch=1.0`，`train_loss=1.7186`，末条日志 `loss=0.9918`，`train_runtime=6.03s`，`nvidia-smi` `peak_mib=1802`，增量 `vram_samples`，回收 `22/24` 文件 + 2 增量显存文件，`adapter_model.safetensors` `35,237,104` B）。
  - **M3-C**：远端 `_runtime.py` 评测（`base loss=3.1782 / char_f1=0.1026` → `finetuned loss=1.1581 / char_f1=0.5312`，`Δloss=-2.0201 / ΔF1=+0.4286`）；远端 `merged` 导出 `job-20261230-111237-041b`（`exp-002-merged`，`exit=0`，收回 `export_manifest.json` + `remote_export_state.json`，`cleanup_remote_export` `cleaned: true`）；远端 Playground `job-20261230-111919-bd1c`（`/health` 200 `adapter: true, device: cuda`，`/v1/chat/completions` 200 `mode: finetuned`，`PG_STOPPED: true`）。
  - **清理记录**：临时实例 `uhost-1ziog46ocdms`（`615s`）与 `uhost-1zisbj1puhac`（`1488s`）已永久删除；原有 `uhost-1zgwhus19t0j`（`Stopped`）未触碰。

### Wave 20 — 永久行数棘轮、安全加固、PR 清理与真机验收清单（`89634ce`，merge `02e1c45`，2026-12-30）

- **行数硬棘轮**：在 `scripts/fitness_check.sh` 固化 `src/ftflow/**/*.py` `< 1,000` 行硬棘轮（白名单仅 `src/ftflow/deploy/remote_agent.py`）；在 `web/scripts/check_hygiene.mjs` 固化 `web/src/**/*.{ts,tsx}` `< 1,000` 行硬棘轮（白名单仅 `web/src/lib/api.generated.ts`，CSS 豁免）并补齐 `web/scripts/check_hygiene.test.mjs`。
- **安全与静态检查加固**：补齐 `_planner_state.py` 软链链守卫与 `_remote_ssh_bootstrap.py` POSIX AST 守卫；在 `docs/guide/gates.md` 纳入 `scripts/acceptance_preflight.py` 的 `mypy` 检查与卫生检查单测。
- **PR 清理追溯**：核对并关闭两个已被 `main` 完整覆盖的旧 PR（0 未移植 diff）：
  - PR #2（`chore/local-ci-act-sharding`）：**CLOSED** — 已由 `2780ce9`（merge `5261c5c`）取代并完整集成 `scripts/local_ci.sh` 与 3 分片 `backend-test`。
  - PR #3（`fix/remote-cloud-gpu-smoke`）：**CLOSED** — 已由 `6a31a84`（merge `fea1145`）完整移植并加固 RTX 3080 Ti `managed_venv` 修复。
- **真机与三端发布验收预检**：新增 `scripts/acceptance_preflight.py` 只读预检脚本与 `docs/guide/hardware-desktop-acceptance.md` 验收手册，对应 `AGENTS.md §1.3` 的 5 项待验门禁。

### Waves 10–19 — 全仓前后端无环模块化拆分与测试类型门禁

- **里程碑**：达成除 `src/ftflow/deploy/remote_agent.py` 与 `web/src/lib/api.generated.ts` 外全仓手写源码 **0 个 `>= 1,000` 行文件**（Wave 19 实测 `src/ftflow/**/*.py` 最大 `deploy/remote.py` 996 行；`web/src/**/*.{ts,tsx}` 最大 `lib/domain_ui.ts` 933 行）。
- **Wave 19**（`4e38849`，merge `0067735`）：消除最后一批 `>= 1,000` 行后端模块（含 `_planner_state.py → _planner_io.py`）并收口 Wave 18 Minor。
- **Wave 18**（`534f4ba`，merge `78989ea`）：拆分 `routes_playground`、`generator`、`autoresearch`、`collect`、`_tools_data_code → _tools_approval` 并压缩 `AGENTS.md`。
- **Wave 17**（`1612f7f`，merge `9b22992`）：拆分 `routes_data`、`selector`、`data_workbench`、`dispatch`、`_planner_actions → _planner_post_actions`（除 `remote_agent.py` 外零 `>= 1,100` 行）并收口 Wave 16 Minor。
- **Wave 16**（`87cf23f`，merge `e71f41a`）：拆分 `dataset_hub`、`model_export`、`routes_projects`、`_chat_store → _chat_db`、`remote → _remote_doctor` 并收口 Wave 15 Minor。
- **Wave 15**（`590edd2`，merge `3d0d3e3`）：拆分 `routes_data`、`routes_mcp`、`_cmd_ops`、`App` 与 `lib/api/{data,projects,v2_ops}`（手写 `web/src` 零 `> 1,000` 行）并收口 Wave 14 Minor。
- **Wave 14**（`e83f6a9`，merge `9cac8ab`）：拆分 `recovery`、`upgrade_regression`、`ProjectManage`、`NewProject`、`Playground → PlaygroundControls`（`web/src/components/` 零 `> 1,000` 行）并收口 Wave 13 Minor。
- **Wave 13**（`1120675`，merge `aeefe19`）：拆分 `generator`、`_cmd_project`、`PublicDatasetPanel`、`DataLabPanel → DataLabCards`、`NewProjectModal → newProjectHelpers` 并收口 Wave 12 Minor。
- **Wave 12**（`a58bc24`，merge `83400ad`）：拆分 `routes_projects`、`importer`、`ChatView`、`TargetsPanel`（`< 650` 行）、`PlaygroundPanel → playgroundHelpers` 并收口 Wave 11 Minor。
- **Wave 11**（`c6cd4b1`，merge `6b02602`）：新增 `web/tsconfig.test.json` 严格测试类型门禁，拆分 `dataset_hub`、`model_export`、`TargetsPanel` 并收口 ingest/测试 Minor。
- **Wave 10**（`02a4643`，merge `5a80d49`）：收口 Wave 9 加固 Minor，拆分 `routes_data` 与 `DataLabPanel`，补齐 `LlamaCppConfirmModal`/`dataLabHelpers` 单测并同步 `README.md`/`docs/guide/gates.md`。

### Wave 9 — 云卡 GPU 修复移植、`llama.cpp b13801` 与桌面退出 UX（`6a31a84`，merge `fea1145`）

- 移植并加固 **PR #3**（已关闭）的 RTX 3080 Ti `managed_venv` 只读脚本重定位、`PROBE_SCRIPT` Conda 探测、`_runtime.py` 同步与非容器 env 修复。
- 固定 `llama.cpp` `b13801` 四平台核验 SHA-256 清单与安全下载器。
- 落地 M4-B R1 交互式安全退出确认弹窗（`DesktopShellControls`）。

### M4-B — Tauri 2 桌面壳与本地 CI（`d6028a5`、`2780ce9`，merge `5261c5c`）

- 落地 Tauri 2 桌面壳、纯标准库 `ftflow-desktop-core` crate 与前后端桥接及发布 CI（ADR-0037）。
- 集成 `scripts/local_ci.sh`（`host`/`act`）、3 分片 `backend-test`、`desktop-core` 目标与 CI job 断言（**取代并关闭 PR #2**）。

### v2.0 — Agent 执行内核与安全加固（Waves 5–8）

- **Wave 8**（`00765fe`）：`--compact` CLI 对等、多引擎 G1–G6 独立工程、P0 数据守卫与 Web ROI 面板。
- **Wave 7**（`28a15d9`）：前端 `React.lazy` 懒分包拆分、跨模态 OOM 自愈修复、全量 pytest 基线清零与实时 `/api` + `/mcp` 冒烟。
- **Wave 6**（`88e655c`）：后端与 `/mcp` 加固、接入 `AdvancedLabsPanel` Web UI 并同步 OpenAPI 契约。
- **Wave 5**（`a63fa2a`）：Safe-AutoResearch、换底座回归、Trace 导入、精简 `/mcp` 与 Distill 2.0（ADR-0036）。

### M5 — 多引擎 SPI、RFT、Tool-Calling 与 VLM（Wave 4，`8292528`）

- 接入 `llamafactory`、`unsloth_trl`、`mlx` 适配器与能力声明、RFT 声明式评分器 DSL、Tool-Calling 守卫及 VLM / `llama-imatrix` 导出（ADR-0035）。

### M4-A — 跨平台、Cloud FinOps 与文档造数（Wave 3，`361045a`）

- 落地跨平台文件锁与路径/权限核心、`--compact` CLI、`web --app`、Cloud FinOps 与文档解析造数（ADR-0034）。

### Stage 0 / M3-C — 技能规范、远端 FinOps 与回流飞轮（Waves 1–2）

- **Wave 2**（`74f2eb5`）：远端导出、远端试聊（Playground）与问答回流飞轮 API/UI 接线。
- **Wave 1**（`da31327`）：规范与 `SKILL.md`、远端 FinOps、并发/泄漏守卫、双序裁判（dual-order judge）、实验追踪与 ROI 估算。

### 已知待真机 / 三端验收项（`AGENTS.md §1.3`）

以下 5 项在当前无 GPU Linux 沙箱内仍为**未验证**，验收步骤与预检命令见 [`docs/guide/hardware-desktop-acceptance.md`](docs/guide/hardware-desktop-acceptance.md)：

1. **M3-A/B/C 真实云卡 GPU 端到端闭环**：CompShare RTX 3080 Ti `managed_venv` 全链路已于 2026-12-30 实测通过；AutoDL、Runpod 多云与 Docker `--gpus` 容器路径（含 `cu118/121/124`）仍待真机实测。
2. **M4-A 跨平台与外部集成真机核验**：Windows `LockFileEx`/`icacls`/`SSH_ASKPASS`、macOS/Windows CI、云厂商实盘 API 与 `docling`/`mineru` 二进制。
3. **M5 多引擎与 VLM 真机核验**：CUDA `unsloth_trl` DAPO/FP8/NVFP4/QAT、Apple Silicon `mlx-lm`/`mlx-vlm` `--dequantize` fuse、`llama-imatrix` 与 `mmproj` 双文件 GGUF。
4. **v2.0 实盘与外部客户端核验**：真实 Claude Code / Cursor 接入精简 `/mcp`、vLLM OPD 前缀 logprobs 与过夜 Safe-AutoResearch GPU 闭环。
5. **M4-B 桌面壳三端打包与签名**：托管三端 CI（`desktop-core` / `desktop-release.yml`）与 SignPath 签名烟雾。
