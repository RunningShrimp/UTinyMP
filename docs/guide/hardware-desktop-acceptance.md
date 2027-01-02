# 真机 GPU、跨平台与桌面发布验收手册

本手册对应 `AGENTS.md §1.3` 待验证区的 5 项门槛，供有真实 GPU、macOS/Windows 或签名凭据的环境逐项复核并留存可复现证据。

## 0. 只读前置检查工具

在目标机仓库根目录执行：

```bash
uv run python scripts/acceptance_preflight.py
uv run python scripts/acceptance_preflight.py --json
uv run python scripts/acceptance_preflight.py --gate m3_cloud_gpu,m5_engines_vlm
uv run python scripts/acceptance_preflight.py --strict
```

状态语义说明：
- `ready`：本地 CLI、依赖、环境变量存在性（仅布尔，不读取值）与宿主能力满足该项前置检查。
- `partial`：部分前置条件已就位（如可在无卡机跑单测与 `/mcp` 冒烟），但缺少真机 GPU 或外部依赖。
- `blocked_env`：关键宿主条件缺失，无法执行真机复核。
- `--strict` 仅在所选全部项均为 `ready` 时返回退出码 `0`，否则返回 `2`。
- **注意**：`ready` / `partial` / `blocked_env` 仅表示前置条件状态，不等同已完成真机验收。

---

## 1. `m3_cloud_gpu` — M3-A/B/C 真实云卡 GPU 端到端闭环

- **目标环境**：Linux + NVIDIA 云卡（CompShare RTX 3080 Ti `managed_venv` 已于 2026-12-30 实测通过；AutoDL 与 Runpod 各至少 1 台及 Docker `--gpus` 容器路径仍待实测）。
- **前置条件**：`ssh`、`ssh-keygen`、`ftflow` CLI；远端可访问 GPU（`managed_venv` 或 Docker `--gpus`）；可选 `compshare` CLI 及 `COMPSHARE_PUBLIC_KEY` / `COMPSHARE_PRIVATE_KEY`（`scripts/acceptance_preflight.py` 仅做存在性布尔探测，不读取值）。
- **参考手册**：[remote-gpu-setup.md](remote-gpu-setup.md)、[gates.md](gates.md)。
- **已验证摘要（2026-12-30，脱敏）**：CompShare RTX 3080 Ti `managed_venv` 全链路 M3-A/B/C 通过（`peak 1802 MiB`、`loss 1.7186→0.9918`、eval `ΔF1 +0.4286`、`merged` 导出与清理、Playground `/health`+chat+stop，临时实例已删除）；Wave 27 已离线落地 `_remote_sync.py` 排除 `checkpoint-*` 暂存与 `SYNC_EXTRA_TIMEOUT = 600`（跨境重测待下次云卡任务）。
- **执行命令**：
  ```bash
  uv run ftflow target add <alias> --host <host> --user <user> --port <port>
  uv run ftflow target test <alias> --accept-new-host-key
  uv run ftflow target deploy <alias>
  uv run ftflow train <project> --target <alias>
  uv run ftflow model export <project> --format merged
  ```
- **通过判据**：上述命令退出码为 `0`；远端遥测 `/jobs/{id}/telemetry` 增量更新；产物 `cmd.json`、`export_manifest.json` 落盘且无密钥泄露。
- **毕业进 §1.1 所需证据**：AutoDL、Runpod/Vast.ai 与 Docker `--gpus`（标注 CUDA 版本 `cu118/121/124` 与容器/venv 模式）实测日志、跨境 adapter 同步重测与远端导出/试聊摘要。

## 2. `m4a_xplat_external` — M4-A 跨平台与外部集成真机核验

- **目标环境**：GitHub Actions `macos-latest` + `windows-latest`（见 `.github/workflows/ci.yml`）；实盘云商 API 与文档解析二进制环境。
- **前置条件**：`Windows`/`Darwin` 宿主、`ssh`、可选 `docling`/`mineru`、`RUNPOD_API_KEY`/`AUTODL_API_KEY`/`VAST_API_KEY`（仅置入环境变量，严禁入仓）。
- **参考手册**：[gates.md](gates.md)。
- **执行命令**：
  ```bash
  uv run pytest tests/test_xplat_core.py tests/test_xplat_runtime.py tests/test_lock.py
  uv run pytest tests/test_cloud_providers.py tests/test_doc_ingest.py
  docling --version && mineru --version
  ```
- **通过判据**：三端 `cross-platform` CI 全绿（退出码 `0`）；Windows `LockFileEx`/`icacls`/`SSH_ASKPASS`、实盘云商 API 与 `docling`/`mineru` 冒烟返回预期结果。
- **毕业进 §1.1 所需证据**：三端 CI 运行链接与退出日志、脱敏后的实盘 API 查询与文档解析冒烟摘要。

## 3. `m5_engines_vlm` — M5 多引擎与 VLM 真机核验

- **目标环境**：Linux + NVIDIA CUDA 机（`unsloth_trl` SFT LoRA/QLoRA、DAPO/GRPO 与 CPU `imatrix` Q4_K_M 量化已实测；CUDA FP8/NVFP4/QAT 仍待实测）与 Apple Silicon `Darwin/arm64` 机（`mlx`）。
- **前置条件**：CUDA 侧 `nvidia-smi` + `unsloth`/`trl`；Mac 侧 `mlx_lm`/`mlx_vlm`；GGUF 侧 `llama-imatrix`/`llama-quantize`。
- **参考手册**：[local-training-smoke.md](local-training-smoke.md)、[gates.md](gates.md)。
- **已验证摘要（脱敏）**：
  - Wave 25-GPU（2026-12-30，CompShare RTX 3080 Ti，`torch 2.16.0+cu132`/`unsloth 2026.12.18`/`peft 0.22.0`）：`/root/.ftflow/venv-unsloth_trl` 通过 `exp-002` SFT LoRA（冷启 `131.153s`、`peak_mib=2534`、含 `adapter_model.safetensors` `35,237,104` B）与 `exp-003` SFT QLoRA 4-bit（热复用 `31.395s`、`peak_mib=1322`、含 `adapter_model.safetensors` `17,640,808` B）；存档 JSON 因路径 bug 导致 `metric_rows`/`log_tail` 为空。
  - Wave 26（2027-01-02，CompShare RTX 3080 Ti，驱动 `595.80`，临时实例 `uhost-1zmgmhjvefrk` 已删）：`sft-proj` QLoRA `exp-002`（`vram_mib=1308`，loss `4.293→2.152`，acc `0.3333→0.612`）、`dpo-proj` QLoRA `exp-001`（`141s`，`vram_mib=1314`，loss `0.6931→0.002579`，margins `0→5.961`）、`grpo-proj` GRPO-DAPO `exp-001`（`167s`，`vram_mib=1358`，自定义 `graders/keyword_reward.py:reward_func` 同步执行，`reward=1.0`，`entropy 2.456→4.58`；一致奖励致 `frac_reward_zero_std=1`、`loss=0`）。本机 CPU 复核（GPU 产出的 `exp-002` adapter）：FP16 merge `988,097,536` B；临时补齐 `conversion/` + `gguf-py/` 后 `llama.cpp b13801` 产出 `model-f16.gguf`（`994,156,512` B）→ `imatrix.dat`（`2,039,008` B）→ `model-q4_k_m.gguf`（`397,813,408` B，ratio `0.4002`）。
  - Wave 27（2027-01-02，零 GPU / 零手动下载 / 零 PyPI `gguf`）：`install_llama_cpp` 内置 `b13801.tar.gz` 转换包（`9.35s`，`conversion/` `142` 文件、`gguf-py/` `29` 文件、`0` 软链）；临时 venv（`torch 2.16.0+cpu`、`transformers 5.27.1`、`pypi_gguf=false`）将 `Qwen2ForCausalLM` 转为 `model-f16.gguf`（`25,547,104` B，`9.98s`）→ 无 `LD_LIBRARY_PATH` `llama-imatrix`（`14,656` B，`1.16s`）→ `model-q4_k_m.gguf`（`16,328,736` B，ratio `0.6392`，`0.46s`）；离线完成 `flat_mlx` OOM 修补与 `_remote_sync.py` 加固（本轮未开云卡）。
- **已知后续事项**：跨境 US→CN `scp` adapter 同步重测待下次云卡任务（代码已落地 `checkpoint-*` 过滤与 `600s` 超时）。
- **执行命令**：
  ```bash
  uv run pytest tests/test_vlm_imatrix_export.py tests/test_m5_toolcall_and_selector.py
  uv run ftflow model export <project> --format gguf --quant q4_k_m --dry-run
  llama-imatrix --help && llama-quantize --help
  ```
- **通过判据**：CUDA `unsloth_trl`（FP8/NVFP4/QAT）与 Apple Silicon `mlx-lm`/`mlx-vlm` `--dequantize` fuse 退出码 `0`；GGUF 魔数与 `mmproj` 双文件校验通过。
- **毕业进 §1.1 所需证据**：CUDA FP8/NVFP4/QAT、Apple Silicon `mlx-lm`/`mlx-vlm` `--dequantize` fuse 与 VLM `mmproj` 双文件 GGUF 的带硬件/显存日志与校验输出摘要。

## 4. `v2_mcp_opd_autoresearch` — v2.0 实盘与外部客户端核验

- **目标环境**：本地安装 Claude Code / Cursor 的开发机 + GPU 目标机（`vllm` OPD / 过夜 Safe-AutoResearch）。
- **前置条件**：`ftflow`、`curl`/`python3`、`vllm` 或 `VLLM_ENDPOINT`/`OPD_ENDPOINT`、`nvidia-smi`、`claude`/`cursor` CLI。
- **参考手册**：[gates.md](gates.md)、[remote-gpu-setup.md](remote-gpu-setup.md)。
- **已验证摘要（2027-01-02，脱敏）**：本机已完成 `/mcp` 9 工具 JSON-RPC 2.0 + L3 审批卡与浏览器深链（`/?view=chat&conversation=conv-...`）验证；本机 CPU 使用 GPU 产出的 `exp-002` adapter 跑通 `eval.py`（`char_f1 0.1993→0.7033`，`loss 2.8246→1.2779`）与 2 轮 `Safe-AutoResearch`（`ar-33707bf68e79`，`stopped_budget`）及 `serve/app.py` `200`；外部 Claude Code/Cursor 客户端、vLLM OPD 前缀 logprobs 与过夜 GPU AutoResearch 仍待实测。
- **执行命令**：
  ```bash
  uv run pytest tests/test_mcp_server.py tests/test_autoresearch.py
  uv run ftflow web --host 127.0.0.1 --port 8765
  curl -fsS -X POST http://127.0.0.1:8765/mcp -H 'Content-Type: application/json' \
    -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
  ```
- **通过判据**：外部客户端稳定发现精简 9 工具且 L3 写操作命中审批门；vLLM OPD 前缀 logprobs 与过夜 Safe-AutoResearch 预算闸门正常收尾（退出码 `0`）。
- **毕业进 §1.1 所需证据**：Claude Code / Cursor 联调记录、OPD 与 AutoResearch 会话报告路径及预算审计摘要。

## 5. `m4b_desktop_release` — M4-B 桌面壳三端打包与签名

- **目标环境**：GitHub Actions 三端构建器（Linux + `webkit2gtk-4.1`、macOS + `xcodebuild`、Windows + `signtool` / `SIGNPATH_API_TOKEN`）。
- **前置条件**：`cargo`、`rustc`、`pnpm`、`node`、`uv`、`desktop/scripts/prepare_python_runtime.py`。
- **参考手册**：[.github/workflows/desktop-release.yml](../../.github/workflows/desktop-release.yml)、[gates.md](gates.md)。
- **执行命令**：
  ```bash
  RUSTFLAGS='-D warnings' cargo test --locked --manifest-path desktop/crates/ftflow-desktop-core/Cargo.toml
  uv run python desktop/scripts/prepare_python_runtime.py --dry-run
  gh workflow run desktop-release.yml
  ```
- **通过判据**：`desktop-core` 零警告通过；三端安装包生成、SHA-256 核验与 SignPath 签名烟雾成功；安装运行后退出确认弹窗符合 R1 不杀训练任务。
- **毕业进 §1.1 所需证据**：`desktop-release.yml` 运行链接、三端安装包 SHA-256 摘要及签名/安全退出冒烟日志。
