# M3-B Dual Container Engines, Dynamic CUDA Selection & Managed Venv Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M3-B (`REQ-CLOUD-002`): dual Podman/Docker abstraction and allowlisted `build_args` in `adapters/container.py` plus parameterized `docker/ftflow-train-gpu.Dockerfile` (default `sdpa`, conditional `--index-url` and `--only-binary=flash-attn`); pure-core `core/runtime_plan.py` (`TargetEnvironment`, `CudaWheelSpec`, `ExecutionPlan`, `PlanOptions`, `select_cuda_wheel`, `decide_execution_plan`, `collect_local_environment`); local control-plane/doctor/supervisor dual-engine wiring (`core/runner.py`, `core/doctor.py`, `supervisor/worker.py`, `supervisor/service.py`); remote environment probe (`remote.probe_environment`), parameterized remote image/GPU/train helpers, `remote.ensure_remote_managed_venv`, and `ExecutionPlan` branching in `deploy/dispatch.py` and `deploy/orchestrate.py`; read-only `GET /api/targets/{alias}/runtime-plan` and `GET /api/runtime/plan` in `api/routes_targets.py`, read-only Agent tool `runtime.plan` via `EXEC_RUNTIME_PLAN` callback (`agent/tools.py`, `agent/planner.py`, `api/app.py`, `cli/main.py`); and frontend `m3b_helpers.ts`, `api.ts`, `TargetsPanel.tsx` card, token-only `.cloud-m3b-*` CSS after `styles.css:6432`, and 13th check script `web/scripts/check_m3b_runtime.mjs`.

**Architecture:** Strictly obey `AGENTS.md §2.1–§2.6`, `§3.1–§3.3`, `§3.6`, `§4 #2–#5/#8/#11`, and `scripts/fitness_check.sh`:
- `src/ftflow/adapters/container.py` remains the sole container argv builder; `detect_engine(preferred)` invokes `podman()` first (catching `FtwError`) before falling back to `shutil.which("docker")` so monkeypatch compatibility locks stay intact on Docker-only hosts.
- `src/ftflow/core/runtime_plan.py` stays pure domain core (stdlib + Pydantic + `core.errors` + `core.hardware` only), with zero reverse imports and zero `"llamafactory"` / `"unsloth"` literals (field name `engine_cli_present`).
- `src/ftflow/deploy/remote.py` keeps `PROBE_SCRIPT` (4/7 fields) untouched and adds a separate `ENV_PROBE_SCRIPT` (sanitizing `|` and `\r\n`, collecting `uid_gid`) / `probe_environment()`. All legacy remote container functions default `engine: str = "podman"` so existing `test_remote.py` calls stay green; `build_container_train_argv(target, job_id, recipe_relative, options: RemoteContainerOptions)` carries `engine` and remote `user` at 4 params.
- `src/ftflow/deploy/orchestrate.py` runs `probe_environment` once inside `preflight_deploy` and routes to `_check_hardware_with_plan` / `_check_image_with_plan` when unpatched, while keeping 3-positional-arg `_check_hardware_remote` / `_check_image` signatures matching `tests/test_orchestrate.py:239, 242`.
- `src/ftflow/agent/tools.py` obeys `R3` and layer boundaries: zero shell execution, zero `deploy`/`supervisor` imports; `target == "local"` runs directly in `tools.py:_runtime_plan` via `core.runtime_plan.collect_local_environment()` (when no executor override is supplied), while remote targets enter strictly via injected `EXEC_RUNTIME_PLAN` callback (registered with `setdefault` in `api/app.py` and `cli/main.py`).
- `src/ftflow/agent/service.py` stays frozen from M3-A (known gap for remote `docker stop -t` documented in ADR-0033).
- `web/src/lib/m3b_helpers.ts` stays zero-import erasable TS; `api.ts` uses `import type`; `.cloud-m3b-*` CSS uses theme tokens only (required because `check_m3a_cloud.mjs:344-348` scans to EOF of `styles.css`).

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, FastAPI, stdlib `os`/`shutil`/`shlex`/`subprocess`/`json`, pytest, ruff, mypy — zero new Python deps, `uv.lock` stays 35 pkgs), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md §6.8` (line 187: `REQ-CLOUD-002`), `§12.1` (line 325), `§12.2` (line 366), `§13` (line 381: `OQ-08`/`OQ-09` archived) · **ADR:** `docs/adr/0033-m3b-dynamic-runtime-engines.md`

## Global Constraints

- **Frozen files (zero diff vs `0e1534d`):** `AGENTS.md` (`388 lines / 32,559 bytes`), `pyproject.toml`, `uv.lock` (35 pkgs), `web/package.json`, `web/pnpm-lock.yaml`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `templates/` (G1–G6 preserved), `src/ftflow/agent/service.py` (M3-A frozen), `src/ftflow/core/{chat,vram,locks,jobs,logs,errors,workspace,selector,models,model_pull,model_export,llama_cpp,importer,data_workbench,settings,paths}.py`, `src/ftflow/api/{common,routes_chat,routes_data,routes_models,routes_export,routes_playground,routes_distill,routes_code,routes_settings,routes_lifecycle}.py`, `web/src/lib/{chat,m1a_helpers,m1b_helpers,m1c_helpers,m1d_helpers,m1e_helpers,m2a_helpers,m2b_helpers,m2c_helpers,m3a_helpers}.ts`, `web/src/components/{ChatView,ChatDataUploadCard,ChatActionCards,DataLabPanel,SynthDataWizard,PublicDatasetPanel,DataReports,ModelConfigPanel,ModelCatalogModal,ModelPullCard,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView,LogsPanel,DoctorPanel,SettingsPanel,TopBar}.tsx`.
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`). This VM has `/usr/bin/docker` (29.10.0), NO `podman`, and NO GPU.
- **Function limits (`AGENTS.md §4 #2`):** Every new or refactored function, helper, and route handler stays `<= 5` parameters (group extras into dataclasses/Pydantic models: `ContainerTrainOptions`, `RemoteContainerOptions`, `_DispatchContext`, `_JobSpecInput`, `PlanOptions`) and `<= 50` lines.
- **Layer purity (`scripts/fitness_check.sh`):** Zero reverse imports in `src/ftflow/core/`, zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` literals in `src/ftflow/core/` outside `core/spec.py`.
- **Verified repo compatibility locks (at `0e1534d`):**
  1. `tests/test_container.py:22-28`: `build_command(tmp_path)` asserts `argv[1:3] == ["run", "--rm"]`, `f"{tmp_path}:/work" in argv`, `argv[-2:] == ["python", "build_data.py"]`, `container.IMAGE in argv` → Docker `--user uid:gid` MUST be placed after `--rm`.
  2. `tests/test_container_digest.py:27-31, 95, 108, 122` & `src/ftflow/cli/main.py:2257-2258`: `gpu_args("all")` defaults to `engine="podman"`; `build_image()` and `image_digest(image)` keep zero-arg/one-arg defaults so monkeypatch lambdas stay green.
  3. `tests/test_runtime_mode.py:48, 73, 90, 142, 180` & `tests/test_settings.py:360, 734, 818`: monkeypatch `container.podman` expecting `"podman"` even on Docker-only hosts → `detect_engine(preferred)` MUST call `podman()` first (catching `FtwError`) before falling back to `shutil.which("docker")`.
  4. `tests/test_supervisor_lifecycle.py:492-509`: `data.build.container` job with no `argv` + fake `podman` in `PATH` asserts `lines[0] == f"podman stop --timeout 5 {runner.container_name(job_id)}"`.
  5. `tests/test_daemon.py:177-187`: `service.name_container` for `podman run` and non-container argv stays identical.
  6. `tests/test_doctor.py:41-51`: `expected_ids` subset (`python_version`, `tool_uv`, `tool_git`, `workspace_ready`, `container_runtime`, `hardware_accelerator`, `train_engine`, `model_cache`) stays present.
  7. `tests/test_remote.py:521-586, 589-649, 672-684, 1118-1136, 1205-1234, 1935-1962`: remote helpers default `engine="podman"` and keep positional signatures (`container_train_argv` remains 5 params); `PROBE_SCRIPT` / `_parse_probe_output` keep 4-field and 7-field compatibility.
  8. `tests/test_dispatch.py:62-80, 124-129, 137-153, 261-288, 682-708`: `FakeRemote` omits `engine`/`build_args`/`probe_environment`/`ensure_remote_managed_venv`; `:137-153` runs with default `mode_explicit=False` and currently asserts `python3 train/train.py` → Task 4 updates `FakeRemote` and aligns `:137-153` honestly with `requested_mode="auto"`.
  9. `tests/test_orchestrate.py:238-243`: `_check_hardware_remote` / `_check_image` are monkeypatched as `lambda *_a:` (positional only) → keep 3-positional-arg call signatures and route unpatched calls through `_check_hardware_with_plan` / `_check_image_with_plan`.
  10. `tests/test_chat_contract.py` & `tests/test_chat_job_report.py:474-494`: no exact count assertion on `TOOL_REGISTRY` / `EXECUTOR_KEYS`; adding optional `EXEC_RUNTIME_PLAN` in `Executors.as_mapping()` preserves existing tests.
  11. `web/scripts/check_m3a_cloud.mjs:138-140, 344-348`: forbids raw colors in `TargetsPanel.tsx` (including comments) and scans from first `.cloud-m3a-` to EOF of `web/src/styles.css` for raw colors (`#hex`, `rgb()`, `rgba()`, `hsl()`, `hsla()`) → `TargetsPanel.tsx` and `.cloud-m3b-*` MUST use CSS tokens only.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline from `AGENTS.md §1.1`, 2026-12-27: 1359 passed, 2 VM baseline failures + 1 timing flake passing solo, 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs && node web/scripts/check_m2c_chat.mjs && node web/scripts/check_m3a_cloud.mjs && node web/scripts/check_m3b_runtime.mjs`.

## Review Focus

1. **Task 1 (`container.py` + GPU Dockerfile):** `detect_engine` calls `podman()` before checking Docker so monkeypatches stay green; `run_args` accepts `user`/`include_user` (local uses `os.getuid():os.getgid()`, remote passes `env.uid_gid` and omits `--user` for `"0:0"` or `None`), placed after `--rm`; `engine` lives inside `ContainerTrainOptions` (keeps `train_command` at 5 params); Docker `gpu_args` emits `["--gpus", "all"]`, `["--gpus", "device=0"]`, or `["--gpus", '"device=0,1"']` (quoted multi-GPU CSV); `validate_build_args` checks `isinstance(..., str)` + zero control/meta chars + `re.fullmatch` + allowlist; `build_image` forwards `build_args` only for `ftflow-train-gpu`; Dockerfile uses POSIX `if ... fi` (`INSTALL_FLASH_ATTN=0` exits `0`, `--only-binary=flash-attn`).
2. **Task 2 (`core/runtime_plan.py`):** pure Pydantic v2 `Strict` models including `TargetEnvironment.accelerator` and `uid_gid`; zero reverse imports and zero engine literals (`engine_cli_present`); explicit `CUDA_WHEEL_TABLE` constants (`cu130` `2.15.0` verified, `cu124`/`cu121`/`cu118` marked unverified on real GPU, zero invented SHA-256); `<11.8` fails closed (`EXIT_PREFLIGHT = 10`); `decide_execution_plan` covers all 6 branches with explicit `mode="container"` fail-closed (`EXIT_NO_RUNTIME = 16`); `collect_local_environment` uses bounded timeouts and leaks zero exceptions.
3. **Task 3 (`runner.py`, `doctor.py`, `supervisor/{service,worker}.py`):** `RuntimeSettings` reads `engine` + `mode_explicit` from frozen `spec.py:167-180`; `running_container_ids` queries available Podman and Docker; `worker._argv` passes `engine` via `ContainerTrainOptions`; `service.name_container` recognizes `podman` and `docker`; `_run_container_stop` reads `job.argv[0]` or `detect_engine` using `--timeout` (`podman`) / `--time` (`docker`); `doctor.run_checks` calls `collect_local_environment()` once and passes it to both `_check_container_runtime` and `_check_runtime_plan`.
4. **Task 4 (`deploy/{remote,dispatch,orchestrate}.py`):** separate `ENV_PROBE_SCRIPT` (sanitizing `|`/`\r\n`, collecting `uid_gid`) + `probe_environment()` (leaving `PROBE_SCRIPT` intact); legacy remote container functions default `engine="podman"`, `container_train_argv` stays 5 params, `build_container_train_argv` takes `RemoteContainerOptions` (4 params, forwarding `engine` and `user`), `build_remote_image` forwards `engine=engine` into `remote_image_digest`; `ensure_remote_managed_venv(target, plan, *, disk_free_gb=None)` guards `plan.cuda_wheel is None`, probes `df -Pk "$HOME"` when `disk_free_gb is None`, quotes `target.get("python")`, pins 5 packages (`torchvision`/`torchaudio`/`torchdata` omitted until M5 VLM); `dispatch_train` uses `requested_mode`, `_DispatchContext`/`_JobSpecInput`, persists `"execution_plan"` in `remote.json`; `orchestrate.preflight_deploy` probes once, keeps 3-arg monkeypatch hooks, and catches `FtwError` (including `EXIT_NO_RUNTIME = 16`).
5. **Task 5 (`routes_targets.py`, `agent/tools.py`, `planner.py`, `api/app.py`, `cli/main.py`):** validate `alias` (`TARGET_ALIAS_PATTERN`), optional `project` (`api.common.project_dir`, `404`), and call `remote.ensure_host_key(root, alias, accept_new=False)` before `probe_environment`; route `decide_execution_plan` `FtwError` via `ftw_problem_response` (HTTP `422` for `EXIT_PREFLIGHT=10`, `503` for `EXIT_NO_RUNTIME=16`), NOT `target_failure`; `runtime.plan` validates `target` (`"local"` or `TARGET_ALIAS_PATTERN`), handles `"local"` directly inside `tools.py:_runtime_plan`, uses `EXEC_RUNTIME_PLAN` for remote targets, and runs `scrub_workspace_text` recursively on output.
6. **Task 6 (`web/`):** zero-import erasable-TS `m3b_helpers.ts`; `import type` in `api.ts`; compact `<RuntimePlanCard />` inside `TargetsPanel.tsx` (`<= 50L / <= 5P` per function, reset inside `resetTokenScopedState`, auto-refresh after test + manual probe button, zero raw colors including comments); token-only `.cloud-m3b-*` CSS after `styles.css:6432`; 13th check script `web/scripts/check_m3b_runtime.mjs`.

---

### Task 1: Dual Podman/Docker Abstraction & Parameterized GPU Dockerfile

**Files:**
- Modify: `src/ftflow/adapters/container.py` (all 266 lines reviewed)
- Modify: `docker/ftflow-train-gpu.Dockerfile` (26 lines)
- Modify: `tests/test_container.py`
- Modify: `tests/test_container_digest.py`

**Interfaces & Exact Signatures:**
- `ContainerEngine = Literal["podman", "docker"]`
- `ENGINE_ORDER: tuple[ContainerEngine, ...] = ("podman", "docker")`
- `ALLOWED_BUILD_ARGS: frozenset[str] = frozenset({"TORCH_VERSION", "TORCH_INDEX_URL", "INSTALL_FLASH_ATTN"})`
- `ALLOWED_TORCH_INDEX_URLS: frozenset[str] = frozenset({"", "https://download.pytorch.org/whl/cu118", "https://download.pytorch.org/whl/cu121", "https://download.pytorch.org/whl/cu124", "https://download.pytorch.org/whl/cu130"})`
- `podman() -> str` (unchanged signature and `EXIT_NO_RUNTIME = 16`).
- `docker() -> str` (raises `FtwError(..., code=EXIT_NO_RUNTIME)` when `shutil.which("docker")` is `None`).
- `validate_engine(engine: str) -> ContainerEngine` (rejects unknown engine with `EXIT_CONFIG = 2`).
- `validate_build_args(build_args: Mapping[str, str] | None) -> dict[str, str]` (enforces `isinstance(k, str)` and `isinstance(v, str)`, `ALLOWED_BUILD_ARGS`, `ALLOWED_TORCH_INDEX_URLS`, **`re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:\+[a-z0-9]+)?", value)`** — never `re.match`/`$` to block trailing `\n` — `INSTALL_FLASH_ATTN in {"0", "1"}`, no control chars `< 0x20`/`0x7F` or shell metacharacters; raises `EXIT_CONFIG = 2`).
- `normalize_digest(raw: str) -> str | None` (strips `repo@` prefix from Docker `RepoDigests[0]`, accepts `sha256:...`).
- `detect_engine(preferred: ContainerEngine | None = None) -> ContainerEngine` (tries preferred first; checks `"podman"` via `podman()` catching `FtwError` so monkeypatches stay active on Docker-only hosts; falls back to the other engine; raises `FtwError(..., code=EXIT_NO_RUNTIME)` when neither works).
- `runtime_binary(engine: ContainerEngine | None = None) -> str`.
- `image_exists(image: str = IMAGE, *, engine: ContainerEngine | None = None) -> bool` (Podman: `image exists`; Docker: `image inspect`, exit 0).
- `build_image(image: str = IMAGE, *, engine: ContainerEngine | None = None, build_args: Mapping[str, str] | None = None) -> str` (validates and appends `--build-arg KEY=VAL` **only** when building `ftflow-train-gpu`; skips unused-arg warnings on `ftflow-runtime`/`ftflow-train`).
- `image_digest(image: str = IMAGE, *, engine: ContainerEngine | None = None) -> str | None` (Podman: `{{.Digest}}`; Docker: `{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}` piped through `normalize_digest`).
- `gpu_args(gpu: str, *, host_is_linux: bool | None = None, cdi_spec_dir: str | None = None, engine: ContainerEngine = "podman") -> list[str]` (Docker exact argv: `gpu == "all"` → `["--gpus", "all"]`, single index e.g. `"0"` → `["--gpus", f"device={gpu}"]`, multi-GPU CSV e.g. `"0,1"` → `["--gpus", f'"device={gpu}"']` because Go CSV reader splits unquoted `device=0,1`; Podman: CDI unchanged).
- `run_args(mount_source: str, extra_args: list[str], *, engine: ContainerEngine = "podman", user: str | None = None, include_user: bool = True) -> list[str]` (5 params; group into `RunArgsOptions` if `> 5` params ever needed. Podman: `--rm`, `--userns=keep-id`; Docker: `--rm` then `--user <uid>:<gid>` placed **after** `--rm`: local uses `f"{os.getuid()}:{os.getgid()}"` when `user is None` and `hasattr(os, "getuid") and hasattr(os, "getgid")`, remote passes `env.uid_gid` and omits `--user` when `user in {None, "0:0"}` or `include_user=False`).
- `stop_args(engine: ContainerEngine, name: str, grace_s: int) -> list[str]` (Podman: `["stop", "--timeout", ...]`; Docker: `["stop", "--time", ...]`).
- `build_command(project_dir: Path, image: str = IMAGE, gpu: str = "", *, engine: ContainerEngine | None = None) -> list[str]` (4 params).
- `ContainerTrainOptions`: add `engine: ContainerEngine | None = None` so `train_command(project_dir: Path, recipe_path: Path, image: str = IMAGE, gpu: str = "", *, options: ContainerTrainOptions | None = None) -> list[str]` stays at **5 params** (`AGENTS.md §4 #2`).

- [ ] **Step 1: Add failing unit tests in `tests/test_container.py` and `tests/test_container_digest.py`**
  - Verify `detect_engine` honors `preferred`, respects `monkeypatch.setattr(container, "podman", ...)` on Docker-only hosts, and falls back to Docker when Podman is absent.
  - Verify Docker `build_command` places `--user uid:gid` after `--rm` (`argv[1:3] == ["run", "--rm"]`), omits `--userns=keep-id`, omits `--user` when `os.getuid` is absent or when `user="0:0"` / `user=None` with `include_user=False`, and honors explicit remote `user="1000:1000"`.
  - Verify Docker `gpu_args("all")` → `["--gpus", "all"]`, `gpu_args("0")` → `["--gpus", "device=0"]`, `gpu_args("0,1")` → `["--gpus", '"device=0,1"']` (note live Docker `--gpus` check is reserved for real GPU host acceptance); verify `stop_args` emits `--timeout` vs `--time`.
  - Verify `image_exists`, `image_digest` (`RepoDigests[0]` normalization and `.Id` fallback), `build_image` forwarding `build_args` only for `ftflow-train-gpu`, and `validate_build_args` (valid keys/URLs pass; non-str, unknown key, non-allowlisted URL, control char, trailing `\n` on `TORCH_VERSION`, bad `INSTALL_FLASH_ATTN` raise `EXIT_CONFIG = 2`).
- [ ] **Step 2: Implement dual-engine support in `src/ftflow/adapters/container.py`**
  - Keep every helper `<= 50` lines and `<= 5` params (keep `build_command` / `train_command` compatible with existing positional args).
- [ ] **Step 3: Parameterize `docker/ftflow-train-gpu.Dockerfile`**
  - Add `ARG TORCH_VERSION=2.15.0`, `ARG TORCH_INDEX_URL=""`, `ARG INSTALL_FLASH_ATTN=0`.
  - Use POSIX `if [ -n "$TORCH_INDEX_URL" ]; then pip install ... --index-url "$TORCH_INDEX_URL" ...; else pip install ...; fi` and `if [ "$INSTALL_FLASH_ATTN" = "1" ]; then pip install --no-cache-dir --no-build-isolation --only-binary=flash-attn flash-attn==2.8.3; fi` (never `[ ... ] && pip ...`, so `INSTALL_FLASH_ATTN=0` exits `0`).
- [ ] **Step 4: Run targeted tests**
  - `uv run pytest tests/test_container.py tests/test_container_digest.py tests/test_runtime_mode.py tests/test_settings.py -q`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/adapters/container.py docker/ftflow-train-gpu.Dockerfile tests/test_container.py tests/test_container_digest.py`
  - `git commit -m "feat(container): 支持 Podman/Docker 双引擎抽象与参数化 GPU Dockerfile"`

---

### Task 2: Pure Domain Runtime Planner (`src/ftflow/core/runtime_plan.py`)

**Files:**
- Create: `src/ftflow/core/runtime_plan.py`
- Create: `tests/test_runtime_plan.py`

**Interfaces & Exact Signatures:**
- `TargetEnvironment(Strict)` with fields: `os_name`, `arch`, `accelerator: Literal["cuda", "mps", "cpu"] = "cpu"`, `driver_version`, `cuda_max_version`, `gpu_name`, `gpu_count`, `compute_capability`, `uid_gid: str | None = None`, `podman_available`, `podman_working`, `docker_available`, `docker_working`, `in_container_instance`, `python_executable`, `python_version`, `torch_version`, `torch_cuda_version`, `engine_cli_present`, `managed_venv_exists`, `managed_venv_python`, `disk_free_gb`, `source: Literal["local", "remote"] = "local"`.
- `CudaWheelSpec(Strict)`: `cuda_tag`, `torch_version`, `torch_index_url`, `install_flash_attn: bool = False`, `attention_backend: Literal["sdpa", "flash_attn"] = "sdpa"`.
- `ExecutionPlan(Strict)`: `mode: Literal["container", "managed_venv", "host"]`, `engine: Literal["podman", "docker"] | None = None`, `image: str | None = None`, `build_args: dict[str, str] = {}`, `cuda_wheel: CudaWheelSpec | None = None`, `python_executable: str | None = None`, `needs_venv_bootstrap: bool = False`, `fallback_used: bool = False`, `reasons: list[str] = []`.
- `@dataclass(frozen=True) class PlanOptions`: `requested_mode: Literal["auto", "container", "host"] = "auto"`, `preferred_engine: Literal["podman", "docker"] = "podman"`, `image: str | None = None`, `gpu: str = "all"`, `allow_flash_attn: bool = False`.
- `CUDA_WHEEL_TABLE` + `select_cuda_wheel(cuda_max_version: str | None, compute_capability: float | None = None, *, accelerator: str = "cuda", allow_flash_attn: bool = False) -> CudaWheelSpec | None`:
  - `>= (13, 0)` → `cu130`, `torch_version="2.15.0"`, `torch_index_url=""` (PyPI default, verified in `docker/ftflow-train-gpu.Dockerfile:5-8`).
  - `(12, 4)–(12, 9)` → `cu124`, `torch_version="2.6.0"`, `torch_index_url="https://download.pytorch.org/whl/cu124"` (**unverified on real GPU**).
  - `(12, 1)–(12, 3)` → `cu121`, `torch_version="2.5.1"`, `torch_index_url="https://download.pytorch.org/whl/cu121"` (**unverified on real GPU**).
  - `(11, 8)–(12, 0)` → `cu118`, `torch_version="2.5.1"`, `torch_index_url="https://download.pytorch.org/whl/cu118"` (**unverified on real GPU**).
  - `< (11, 8)` → raise `FtwError(..., code=EXIT_PREFLIGHT)`.
  - Zero invented SHA-256 digests; non-`cu130` `torch_version` constants and `--index-url` wheel compatibility require real GPU host verification.
- `decide_execution_plan(env: TargetEnvironment, options: PlanOptions | None = None) -> ExecutionPlan`.
- `collect_local_environment(*, engine_cli_present: bool | None = None) -> TargetEnvironment` (reuses `hardware.collect_local()` including `accelerator`, captures local `uid_gid` when `hasattr(os, "getuid") and hasattr(os, "getgid")`, bounded `timeout=5` `podman info` / `docker info`, checks `/.dockerenv` and `/run/.containerenv`, checks `~/.ftflow/venv/bin/python`, never raises on missing binaries).
  - **Fitness check note:** Do NOT write `"llamafactory"` or `"unsloth"` anywhere in `src/ftflow/core/runtime_plan.py`! For local CLI detection, accept optional `engine_cli_present: bool | None = None` (default `False` or probed via an injected callback / `os.environ.get("FTFLOW_TRAIN_BINARY")` when set).

- [ ] **Step 1: Write failing unit tests in `tests/test_runtime_plan.py`**
  - Cover all `select_cuda_wheel` buckets (`13.4`, `13.0`, `12.8`, `12.4`, `12.2`, `11.8`, `11.7` fail-closed `EXIT_PREFLIGHT = 10`, `None`, non-CUDA `accelerator="cpu"`/`"mps"`, `allow_flash_attn` gated on `compute_capability >= 8.0`).
  - Cover all `decide_execution_plan` scenarios: preferred working engine, preferred→fallback engine (`fallback_used=True`), no-nested-Docker cloud container instance (`managed_venv` reuse vs bootstrap, including CPU-only Linux yielding `cuda_wheel=None`), macOS/MPS (`host`), explicit `requested_mode="host"`, explicit `requested_mode="container"` with no working daemon (fail-closed `EXIT_NO_RUNTIME = 16`).
  - Cover `collect_local_environment` tolerating missing binaries / timeouts / corrupt outputs and setting `accelerator` + `uid_gid`.
- [ ] **Step 2: Implement `src/ftflow/core/runtime_plan.py`**
- [ ] **Step 3: Run targeted tests + `scripts/fitness_check.sh`**
  - `uv run pytest tests/test_runtime_plan.py -q && bash scripts/fitness_check.sh`
- [ ] **Step 4: Commit**
  - `git add src/ftflow/core/runtime_plan.py tests/test_runtime_plan.py`
  - `git commit -m "feat(core): 新增纯领域 runtime_plan 动态运行与 CUDA 选型器"`

---

### Task 3: Control Plane, Doctor & Local Supervisor Dual-Engine Wiring

**Files:**
- Modify: `src/ftflow/core/runner.py:92-112, 161-181, 231-246, 279-294, 426-449, 641-657`
- Modify: `src/ftflow/core/doctor.py:203-222, 358-390` (plus add read-only `runtime_plan` check)
- Modify: `src/ftflow/supervisor/worker.py:71-101`
- Modify: `src/ftflow/supervisor/service.py:282-287, 497-548`
- Modify: `tests/test_runtime_mode.py`, `tests/test_doctor.py`, `tests/test_supervisor_lifecycle.py`, `tests/test_daemon.py`

**Interfaces & Details:**
- `RuntimeSettings`: add `engine: Literal["podman", "docker"] = "podman"` and `mode_explicit: bool = False`, read from `project.runtime.engine` (`core/spec.py:169`) and `"mode" in runtime.model_fields_set`.
- `runner.py`: pass `engine = container.detect_engine(settings.engine)` in `describe_build`, `describe_train`, `_train_argv` (passing `engine` inside `ContainerTrainOptions` so `train_command` stays 5 params); `running_container_ids()` queries both `podman` and `docker` when available (bounded by `CONTAINER_TIMEOUT_S = 10`).
- `worker.py`: `_argv` resolves `engine = container.detect_engine(settings.engine)` and passes `engine` via `ContainerTrainOptions` (`train_command`) or `engine=engine` (`build_command`).
- `service.py`: `name_container` recognizes both `"podman"` and `"docker"` in `Path(argv[0]).name`; `_stop_container_gracefully` derives engine from `job.argv[0]` if present else `container.detect_engine()` and calls `_run_container_stop` with `--timeout` (`podman`) or `--time` (`docker`), preserving `tests/test_supervisor_lifecycle.py:507`.
- `doctor.py`: `run_checks` (`:358-390`) calls `env = runtime_plan.collect_local_environment()` **once** and passes `env` into both `_check_container_runtime(env)` and `_check_runtime_plan(env)` (keep optional `env: TargetEnvironment | None = None` default on each helper); `_check_container_runtime` reports both Podman and Docker as first-class supported runtimes (no "默认容器运行时为 podman"); `_check_runtime_plan` emits check id `"runtime_plan"` without dropping any existing check id (`tests/test_doctor.py:41-51`).

- [ ] **Step 1: Add failing tests**
  - `test_runtime_mode.py`: `engine: docker` in `project.yaml` produces Docker argv with `--user` after `--rm`.
  - `test_supervisor_lifecycle.py`: Docker `argv` job calls `docker stop --time 5 <name>` while existing Podman test (`:507`) stays untouched and green.
  - `test_daemon.py`: `name_container` inserts `--name` for `docker run`.
  - `test_doctor.py`: Docker-only host reports first-class Docker support (no "默认容器运行时为 podman"), calls `collect_local_environment` once per `run_checks`, and includes `"runtime_plan"` check; CUDA `< 11.8` emits warn/error.
- [ ] **Step 2: Update `runner.py`, `worker.py`, `service.py`, `doctor.py`**
- [ ] **Step 3: Run targeted tests**
  - `uv run pytest tests/test_runtime_mode.py tests/test_doctor.py tests/test_supervisor_lifecycle.py tests/test_daemon.py -q`
- [ ] **Step 4: Commit**
  - `git add src/ftflow/core/runner.py src/ftflow/core/doctor.py src/ftflow/supervisor/worker.py src/ftflow/supervisor/service.py tests/test_runtime_mode.py tests/test_doctor.py tests/test_supervisor_lifecycle.py tests/test_daemon.py`
  - `git commit -m "feat(runner,supervisor,doctor): 适配双容器引擎与 runtime_plan 体检项"`

---

### Task 4: Remote Environment Probe, Parameterized Remote Docker/Podman & Managed Venv

**Files:**
- Modify: `src/ftflow/deploy/remote.py` (`ENV_PROBE_SCRIPT`, `probe_environment`, `RemoteContainerOptions`, `build_container_train_argv`, `ensure_remote_managed_venv`, and `engine`/`build_args` on `:2012-2214`)
- Modify: `src/ftflow/deploy/dispatch.py:100-164, 370-436`
- Modify: `src/ftflow/deploy/orchestrate.py:195-234, 322-351`
- Modify: `tests/test_remote.py`, `tests/test_dispatch.py` (`FakeRemote` + `:137-153`), `tests/test_orchestrate.py`

**Interfaces & Details:**
- Keep `PROBE_SCRIPT` (`:121-129`) and `_parse_probe_output` (`:992-1016`) intact for `tests/test_remote.py:1935-1962`.
- Add `ENV_PROBE_SCRIPT` and `probe_environment(root: Path, alias: str) -> TargetEnvironment` (single SSH round-trip parsing OS, arch, `accelerator`, NVIDIA driver, max CUDA, GPU name/count/CC, **`uid_gid` from `$(id -u):$(id -g)`**, `podman` & `docker` CLI + `timeout 5 ... info`, `/.dockerenv` / `/run/.containerenv`, Python path/version, torch/CUDA, engine CLI presence, `~/.ftflow/venv/bin/python`, free disk GB). Sanitize `|` and `\r\n` from free-text fields (`gpu_name`, `python3 -V`, `torch.__version__`, etc. via `tr '\r\n|' '   '`) and enforce exact field count in `_parse_env_probe`.
- Parameterize legacy remote container helpers (`remote_image_digest`, `build_remote_image`, `ensure_remote_image`, `_gpu_probe`, `gpu_plan`) with keyword-only `engine: str = "podman"` (and `build_args: Mapping[str, str] | None = None` on `build_remote_image` / `ensure_remote_image`, forwarding `build_args` only for `ftflow-train-gpu`), validating `engine` and `build_args` and quoting every remote shell argument via `shlex.quote`.
  - **`build_remote_image` (`remote.py:2055`):** MUST forward `engine=engine` into `remote_image_digest(target, image, engine=engine)`!
  - **`gpu_plan`:** Docker uses `--gpus all` / `--gpus device=<gpu>` / `--gpus '"device=<gpu>"'` (quoted multi-GPU CSV matching Task 1).
  - **Remote `--user` UID/GID isolation & `<= 5` params:** keep `container_train_argv(target, job_id, recipe_relative, image, extra_args)` backward-compatible at **5 params** (delegating to Podman default). Add `@dataclass(frozen=True) class RemoteContainerOptions` (`image: str`, `extra_args: list[str]`, `engine: str = "podman"`, `user: str | None = None`) and `remote.build_container_train_argv(target, job_id, recipe_relative, options: RemoteContainerOptions) -> list[str]` (**4 params**), forwarding `engine=options.engine`, `user=options.user`, and `include_user=options.user not in {None, "0:0"}` to `container.run_args(...)` (never leaking control-plane UID/GID).
- Add `MIN_MANAGED_VENV_DISK_GB = 10` and `ensure_remote_managed_venv(target: dict[str, Any], plan: ExecutionPlan, *, disk_free_gb: int | None = None) -> str`:
  - Skips install when `not plan.needs_venv_bootstrap` and venv python is executable.
  - Checks `disk_free_gb < MIN_MANAGED_VENV_DISK_GB` when known, or probes `df -Pk "$HOME"` remotely when `disk_free_gb is None`.
  - Explicitly guards `plan.cuda_wheel is None` (CPU-only Linux routed to `managed_venv` installs CPU wheel / skips CUDA `--index-url` instead of raising `AttributeError`).
  - Uses `shlex.quote(str(target.get("python") or "python3"))` instead of hardcoded `python3 -m venv`.
  - Installs pinned packages (`torch==<validated>`, `llamafactory==0.9.5`, `bitsandbytes==0.51.0`, `modelscope==1.40.2`, `liger-kernel==0.8.6`; `torchvision`/`torchaudio`/`torchdata` omitted unless needed for VLM in M5; `cu118`/`cu121`/`cu124` `--index-url` wheel compatibility requires real GPU host verification; zero unvalidated interpolation).
- `dispatch.dispatch_train`: after acquiring locks and checking busy alias:
  - Calls `env = remote.probe_environment(root, alias)`, sets **`requested_mode = settings.mode if settings.mode_explicit else "auto"`**, computes `ExecutionPlan`, saves `plan.model_dump()` as `"execution_plan"` in `run_dir/remote.json`.
  - Group `_remote_argv` and `_job_spec` extras into frozen dataclasses (`_DispatchContext` / `_JobSpecInput`) so every helper stays `<= 5` params and `<= 50` lines.
  - Branches: `container` (`ensure_remote_image`, `gpu_plan`, `ensure_remote_cache`, `build_container_train_argv` with `engine=plan.engine` and `user=env.uid_gid`) vs `managed_venv` (`ensure_remote_managed_venv(target, plan, disk_free_gb=env.disk_free_gb)`, `plan.python_executable`, `PATH_PREFIX` from `Path(plan.python_executable).parent`) vs `host`.
  - **`tests/test_dispatch.py`:** Update `FakeRemote` with optional `engine`/`build_args`, `build_container_train_argv`, `ensure_remote_managed_venv`, and `probe_environment` defaulting to Linux CUDA 12.4 `TargetEnvironment` (`podman_available=True`, `podman_working=True`, `uid_gid="1000:1000"`, `disk_free_gb=100`, `source="remote"`) so `:261-288` and `:682-708` stay green. Update `:137-153` (`test_dispatch_syncs_dispatches_and_collects`, default `mode_explicit=False`) honestly to assert the planned `container` (`podman`) argv (or set `fake.env` to `managed_venv` and assert `[managed_venv_python, "train/train.py", ...]`), and add dedicated tests for Docker (remote `user` UID/GID isolation), `managed_venv` bootstrap/reuse, and explicit `mode="host"` preserving `python3 train/train.py`.
- `orchestrate.py`: `preflight_deploy` (`:322-351`) runs `remote.probe_environment(root, alias)` **once** and computes `plan` (`requested_mode = settings.mode if settings.mode_explicit else "auto"`). Keep 3-positional-arg `_check_hardware_remote(root, alias, project_dir)` and `_check_image(root, alias, project_dir)` (`tests/test_orchestrate.py:239, 242`); when unpatched (identity check against `_DEFAULT_CHECK_HARDWARE_REMOTE` / `_DEFAULT_CHECK_IMAGE`), invoke `_check_hardware_with_plan(root, alias, project_dir, env, plan)` / `_check_image_with_plan(root, alias, project_dir, plan)`. Catch `FtwError` (including `EXIT_NO_RUNTIME = 16` when explicit `mode="container"` finds no working daemon, and `EXIT_PREFLIGHT = 10` for CUDA `< 11.8`), returning `Check("HARDWARE", False, exc.message, exc.hint or "")`. When `plan.mode == "managed_venv"`, `_check_hardware_with_plan` reports managed venv fallback and `_check_image_with_plan` returns `Check("IMAGE_DIGEST", True, "托管隔离 venv 模式不经镜像（n/a）")`.

- [ ] **Step 1: Add failing tests in `tests/test_remote.py`, `tests/test_dispatch.py`, `tests/test_orchestrate.py`**
  - `test_remote.py`: `probe_environment` parsing (`uid_gid`, `accelerator`, `|`/`\r\n` sanitization, wrong field count, Docker host, no-nested-Docker cloud container with/without venv), Docker `remote_image_digest`/`build_remote_image` (verifying `engine=engine` passed to `remote_image_digest`)/`ensure_remote_image`/`gpu_plan` (`"all"`, `"0"`, `"0,1"`)/`build_container_train_argv` (with `user="1000:1000"`, `user="0:0"`, `user=None`) and legacy 5-arg `container_train_argv`, `ensure_remote_managed_venv` (reuse skip, bootstrap install with 5 pinned packages, `df -Pk "$HOME"` when `disk_free_gb is None`, `plan.cuda_wheel is None` CPU path, quoted `target["python"]`, low-disk fail-closed, bad URL fail-closed).
  - `test_dispatch.py`: update `FakeRemote` and `:137-153`, add Docker `dispatch_train` (verifying remote `uid_gid` forwarded), `managed_venv` bootstrap/reuse (`"execution_plan"` saved in `remote.json`, `PATH_PREFIX`, `ensure_remote_managed_venv` called only when `needs_venv_bootstrap=True`), and explicit `mode="host"` tests.
  - `test_orchestrate.py`: verify `probe_environment` runs once, `managed_venv` target passes `IMAGE_DIGEST`, explicit `mode="container"` without daemon catches `EXIT_NO_RUNTIME = 16` into failed `HARDWARE` check, and existing 3-arg monkeypatch test stays green.
- [ ] **Step 2: Implement changes in `remote.py`, `dispatch.py`, `orchestrate.py`**
- [ ] **Step 3: Run targeted tests + `scripts/fitness_check.sh`**
  - `uv run pytest tests/test_remote.py tests/test_dispatch.py tests/test_orchestrate.py -q && bash scripts/fitness_check.sh`
- [ ] **Step 4: Commit**
  - `git add src/ftflow/deploy/remote.py src/ftflow/deploy/dispatch.py src/ftflow/deploy/orchestrate.py tests/test_remote.py tests/test_dispatch.py tests/test_orchestrate.py`
  - `git commit -m "feat(deploy): 新增远端环境探测、双引擎构建与托管隔离 venv 派发"`

---

### Task 5: Read-Only API Routes & Agent `runtime.plan` Tool

**Files:**
- Modify: `src/ftflow/api/routes_targets.py`
- Modify: `src/ftflow/api/app.py:434-437`
- Modify: `src/ftflow/agent/tools.py` (add `TOOL_RUNTIME_PLAN`, `EXEC_RUNTIME_PLAN`, `RuntimePlanParams`, `_runtime_plan`, register in `TOOL_REGISTRY`)
- Modify: `src/ftflow/agent/planner.py:62-68, 1760-1784` (import `EXEC_RUNTIME_PLAN` and add optional `runtime_plan: Any = None` to `class Executors:`)
- Modify: `src/ftflow/cli/main.py:2727-2730` (wire `EXEC_RUNTIME_PLAN` with `setdefault`)
- Modify: `tests/test_api_targets.py`, `tests/test_agent_tools_chat.py`

**Interfaces & Details:**
- `routes_targets.py`:
  - `GET /api/targets/{alias}/runtime-plan` (validate `alias` via `TARGET_ALIAS_PATTERN` at `api/common.py:69`; optional `project: str | None = None` validated via `api.common.project_dir(root, project)` at `api/common.py:332-338`, returning `404` on traversal/missing): calls `remote.ensure_host_key(root, alias, accept_new=False)` (matches `routes_targets.py:310`) before `remote.probe_environment(root, alias)` — SSH/remote `FtwError` routes through `target_failure` (`RemoteNotFound` → `404`, host-key/unreachable → `502`, remote disk/env precheck → `507`). Calls `runtime_plan.decide_execution_plan(env, opts)` — **decision `FtwError` (CUDA `< 11.8` `EXIT_PREFLIGHT = 10` or explicit `mode="container"` `EXIT_NO_RUNTIME = 16`) MUST route through `ftw_problem_response` (HTTP `422` for `10`, `503` for `16`), NOT `target_failure` (which maps `10` to `507`)**. Returns `scrub_obj(root, {"environment": env.model_dump(), "plan": plan.model_dump()})`.
  - `GET /api/runtime/plan` (optional `project: str | None = None` validated via `api.common.project_dir(root, project)`): calls `runtime_plan.collect_local_environment()` + `runtime_plan.decide_execution_plan(env, opts)` (decision `FtwError` routes through `ftw_problem_response` → `422`/`503`), returns scrubbed `{environment, plan}`.
  - Helper `_plan_options_for_project(root, project)` uses `api.common.project_dir(root, project)` and reads `project.runtime` when `project` is given, returning `runtime_plan.PlanOptions(...)` (with `requested_mode = settings.mode if settings.mode_explicit else "auto"`).
- `agent/tools.py`:
  - `TOOL_RUNTIME_PLAN = "runtime.plan"` (`tier="L1"`), `EXEC_RUNTIME_PLAN = "runtime_plan"`, added to `EXECUTOR_KEYS`.
  - `RuntimePlanParams(BaseModel, extra="forbid")`: `target: str = "local"` (validated as `"local"` or matching `TARGET_ALIAS_PATTERN` / `chat.TARGET_ALIAS_RE` with traversal guards matching `agent/tools.py:509-530`), `project: Annotated[str | None, StringConstraints(pattern=PROJECT_NAME)] = None`.
  - `_runtime_plan` explicitly handles `target == "local"` **inside `agent/tools.py`** (calling `core.runtime_plan.collect_local_environment()` + `decide_execution_plan(...)` when no executor override is provided), while remote targets require `executors.get(EXEC_RUNTIME_PLAN)` (zero shell execution, zero `deploy`/`supervisor` imports). Runs `scrub_workspace_text` (`agent/tools.py:777-782`) recursively over all string values in the returned `{"target", "environment", "plan"}` payload.
- `api/app.py` and `cli/main.py`: register `_runtime_plan_adapter(ws_root, target, project)` via `executors_map.setdefault(tools.EXEC_RUNTIME_PLAN, ...)` matching `EXEC_LIST_TARGETS` / `EXEC_PREFLIGHT_REMOTE`.

- [ ] **Step 1: Add failing tests in `tests/test_api_targets.py` and `tests/test_agent_tools_chat.py`**
  - Verify `GET /api/targets/{alias}/runtime-plan` (with and without `project`, `ensure_host_key(accept_new=False)` called before probe, invalid alias, path-traversal/missing `project` → `404`, CUDA `< 11.8` → HTTP `422` NOT `507`, `EXIT_NO_RUNTIME = 16` → `503`, `RemoteNotFound` → `404`, unreachable → `502`, scrubbed paths) and `GET /api/runtime/plan` (including CUDA `< 11.8` → `422`).
  - Verify `runtime.plan` tool (`extra="forbid"`, L1 read-only, `target` validation rejecting traversal/metachars, local default directly inside `tools.py`, remote via `EXEC_RUNTIME_PLAN`, missing remote executor raises `EXIT_CONFIG`, recursive `scrub_workspace_text` removes absolute workspace paths and secrets).
- [ ] **Step 2: Implement routes, tool, and composition-root wiring**
- [ ] **Step 3: Run targeted tests + `scripts/fitness_check.sh`**
  - `uv run pytest tests/test_api_targets.py tests/test_agent_tools_chat.py tests/test_chat_contract.py tests/test_chat_job_report.py -q && bash scripts/fitness_check.sh`
- [ ] **Step 4: Commit**
  - `git add src/ftflow/api/routes_targets.py src/ftflow/api/app.py src/ftflow/agent/tools.py src/ftflow/agent/planner.py src/ftflow/cli/main.py tests/test_api_targets.py tests/test_agent_tools_chat.py`
  - `git commit -m "feat(api,agent): 新增只读 runtime-plan 端点与 runtime.plan 工具"`

---

### Task 6: Frontend Runtime Plan Card, Helpers, Styles & 13th Check Script

**Files:**
- Create: `web/src/lib/m3b_helpers.ts`
- Modify: `web/src/lib/api.ts` (append after target block `:2385`, `import type` only)
- Modify: `web/src/components/TargetsPanel.tsx` (add compact `<RuntimePlanCard />` in JSX `:1156-1192`, reset card state inside `resetTokenScopedState` at `:1108-1119`, wire on-demand probe + auto-refresh after test)
- Modify: `web/src/styles.css` (append token-only `.cloud-m3b-*` after `:6432`)
- Create: `web/scripts/check_m3b_runtime.mjs`

**Interfaces & Details:**
- `web/src/lib/m3b_helpers.ts`: zero `import` / `export ... from`, Node 22 erasable TS only. Exports:
  - `ExecutionMode`, `RuntimeEngine`, `CudaWheelLike`, `ExecutionPlanLike`, `RuntimeBadgeTone`
  - `formatExecutionModeBadge(plan)` (`"Docker"` / `"Podman"` / `"托管隔离 venv"` / `"本机宿主"`)
  - `formatCudaWheelSummary(wheel)` (e.g. `"CUDA cu124 · PyTorch 2.6.0 · sdpa"` or `"无 CUDA 需求"`)
  - `shouldShowBootstrapNotice(plan)` (`plan.mode === "managed_venv" && plan.needs_venv_bootstrap === true`)
  - `formatPlanReasons(reasons)` (clean non-empty strings)
  - `planBadgeTone(plan)` (`"ok"` / `"warn"` / `"muted"`)
- `web/src/lib/api.ts`: `import type` from `./m3b_helpers`; add `TargetEnvironment`, `CudaWheelSpec`, `ExecutionPlan`, `RuntimePlanResponse`, `fetchTargetRuntimePlan(token, alias, project?)`, `fetchLocalRuntimePlan(token, project?)`.
- `web/src/components/TargetsPanel.tsx`: add `<RuntimePlanCard />` ("动态运行方案") using `.cloud-m3b-*` classes; reset its state inside `resetTokenScopedState` (`:1108-1119`); keep all functions `<= 50` lines and `<= 5` params; zero `any`, zero raw colors (**including comments**, matching `check_m3a_cloud.mjs:138-140`), zero `window.confirm`, zero `<a href>`, zero bare `✓`/`✗`.
- `web/src/styles.css`: append token-only `.cloud-m3b-*` rules after EOF (`:6432`) — zero `#hex`/`rgb()`/`rgba()`/`hsl()`/`hsla()` (keeps `check_m3a_cloud.mjs:344-348` green!).
- `web/scripts/check_m3b_runtime.mjs`: 13th check script testing `m3b_helpers.ts` runtime assertions, zero-import/erasable-TS purity, `api.ts` `import type` & symbols, `TargetsPanel.tsx` hygiene, and `.cloud-m3b-*` CSS coverage & token purity.

- [ ] **Step 1: Write `web/src/lib/m3b_helpers.ts` and `web/scripts/check_m3b_runtime.mjs`**
- [ ] **Step 2: Add types/fetchers to `web/src/lib/api.ts`, `<RuntimePlanCard />` + `resetTokenScopedState` reset to `TargetsPanel.tsx`, and `.cloud-m3b-*` tokens to `styles.css`**
- [ ] **Step 3: Run full frontend gate**
  - `pnpm -C web build`
  - Run all 13 `node web/scripts/check_*.mjs` scripts (including `check_m3a_cloud.mjs` and `check_m3b_runtime.mjs`).
- [ ] **Step 4: Run full backend gate**
  - `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Verify zero frozen files touched & commit**
  - `git add web/src/lib/m3b_helpers.ts web/src/lib/api.ts web/src/components/TargetsPanel.tsx web/src/styles.css web/scripts/check_m3b_runtime.mjs`
  - `git commit -m "feat(web,targets): 新增动态运行方案卡片、m3b_helpers 与 check_m3b_runtime 自检"`
