# M3-B Dual Container Engines, Dynamic CUDA Selection & Managed Venv Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M3-B (`REQ-CLOUD-002`): dual Podman/Docker abstraction and allowlisted `build_args` in `adapters/container.py` plus parameterized `docker/ftflow-train-gpu.Dockerfile` (default `sdpa`, conditional `--index-url` and `--only-binary=flash-attn`); pure-core `core/runtime_plan.py` (`TargetEnvironment`, `CudaWheelSpec`, `ExecutionPlan`, `PlanOptions`, `select_cuda_wheel`, `decide_execution_plan`, `collect_local_environment`); local control-plane/doctor/supervisor dual-engine wiring (`core/runner.py`, `core/doctor.py`, `supervisor/worker.py`, `supervisor/service.py`); remote environment probe (`remote.probe_environment`), parameterized remote image/GPU/train helpers, `remote.ensure_remote_managed_venv`, and `ExecutionPlan` branching in `deploy/dispatch.py` and `deploy/orchestrate.py`; read-only `GET /api/targets/{alias}/runtime-plan` and `GET /api/runtime/plan` in `api/routes_targets.py`, read-only Agent tool `runtime.plan` via `EXEC_RUNTIME_PLAN` callback (`agent/tools.py`, `agent/planner.py`, `api/app.py`, `cli/main.py`); and frontend `m3b_helpers.ts`, `api.ts`, `TargetsPanel.tsx` card, token-only `.cloud-m3b-*` CSS after `styles.css:6432`, and 13th check script `web/scripts/check_m3b_runtime.mjs`.

**Architecture:** Strictly obey `AGENTS.md §2.1–§2.6`, `§3.1–§3.3`, `§3.6`, `§4 #2–#5/#8/#11`, and `scripts/fitness_check.sh`:
- `src/ftflow/adapters/container.py` remains the sole container argv builder; `detect_engine(preferred)` invokes `podman()` first (catching `FtwError`) before falling back to `shutil.which("docker")` so monkeypatch compatibility locks stay intact on Docker-only hosts.
- `src/ftflow/core/runtime_plan.py` stays pure domain core (stdlib + Pydantic + `core.errors` + `core.hardware` only), with zero reverse imports and zero `"llamafactory"` / `"unsloth"` literals (field name `engine_cli_present`).
- `src/ftflow/deploy/remote.py` keeps `PROBE_SCRIPT` (4/7 fields) untouched and adds a separate `ENV_PROBE_SCRIPT` / `probe_environment()`. All remote container functions default `engine: str = "podman"` so existing `test_remote.py` calls stay green.
- `src/ftflow/deploy/orchestrate.py` keeps 3-positional-arg `_check_hardware_remote` / `_check_image` signatures matching `tests/test_orchestrate.py:239, 242`.
- `src/ftflow/agent/tools.py` obeys `R3` and layer boundaries: zero shell execution, zero `deploy`/`supervisor` imports; remote probe enters strictly via injected `EXEC_RUNTIME_PLAN` callback (registered with `setdefault` in `api/app.py` and `cli/main.py`).
- `src/ftflow/agent/service.py` stays frozen from M3-A (known gap for remote `docker stop -t` documented in ADR-0033).
- `web/src/lib/m3b_helpers.ts` stays zero-import erasable TS; `api.ts` uses `import type`; `.cloud-m3b-*` CSS uses theme tokens only (required because `check_m3a_cloud.mjs:344-348` scans to EOF of `styles.css`).

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, FastAPI, stdlib `os`/`shutil`/`shlex`/`subprocess`/`json`, pytest, ruff, mypy — zero new Python deps, `uv.lock` stays 35 pkgs), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md §6.8` (line 187: `REQ-CLOUD-002`), `§12.1` (line 325), `§12.2` (line 366), `§13` (line 381: `OQ-08`/`OQ-09` archived) · **ADR:** `docs/adr/0033-m3b-dynamic-runtime-engines.md`

## Global Constraints

- **Frozen files (zero diff vs `0e1534d`):** `AGENTS.md` (`388 lines / 32,559 bytes`), `pyproject.toml`, `uv.lock` (35 pkgs), `web/package.json`, `web/pnpm-lock.yaml`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `templates/` (G1–G6 preserved), `src/ftflow/agent/service.py` (M3-A frozen), `src/ftflow/core/{chat,vram,locks,jobs,logs,errors,workspace,selector,models,model_pull,model_export,llama_cpp,importer,data_workbench,settings,paths}.py`, `src/ftflow/api/{common,routes_chat,routes_data,routes_models,routes_export,routes_playground,routes_distill,routes_code,routes_settings,routes_lifecycle}.py`, `web/src/lib/{chat,m1a_helpers,m1b_helpers,m1c_helpers,m1d_helpers,m1e_helpers,m2a_helpers,m2b_helpers,m2c_helpers,m3a_helpers}.ts`, `web/src/components/{ChatView,ChatDataUploadCard,ChatActionCards,DataLabPanel,SynthDataWizard,PublicDatasetPanel,DataReports,ModelConfigPanel,ModelCatalogModal,ModelPullCard,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView,LogsPanel,DoctorPanel,SettingsPanel,TopBar}.tsx`.
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`). This VM has `/usr/bin/docker` (29.10.0), NO `podman`, and NO GPU.
- **Function limits (`AGENTS.md §4 #2`):** Every new or refactored function, helper, and route handler stays `<= 5` parameters (group extras into dataclasses/Pydantic models) and `<= 50` lines.
- **Layer purity (`scripts/fitness_check.sh`):** Zero reverse imports in `src/ftflow/core/`, zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` literals in `src/ftflow/core/` outside `core/spec.py`.
- **Verified repo compatibility locks (at `0e1534d`):**
  1. `tests/test_container.py:22-28`: `build_command(tmp_path)` asserts `argv[1:3] == ["run", "--rm"]`, `f"{tmp_path}:/work" in argv`, `argv[-2:] == ["python", "build_data.py"]`, `container.IMAGE in argv` → Docker `--user uid:gid` MUST be placed after `--rm`.
  2. `tests/test_container_digest.py:27-31, 95, 108, 122` & `src/ftflow/cli/main.py:2257-2258`: `gpu_args("all")` defaults to `engine="podman"`; `build_image()` and `image_digest(image)` keep zero-arg/one-arg defaults so monkeypatch lambdas stay green.
  3. `tests/test_runtime_mode.py:48, 73, 90, 142, 180` & `tests/test_settings.py:360, 734, 818`: monkeypatch `container.podman` expecting `"podman"` even on Docker-only hosts → `detect_engine(preferred)` MUST call `podman()` first (catching `FtwError`) before falling back to `shutil.which("docker")`.
  4. `tests/test_supervisor_lifecycle.py:492-509`: `data.build.container` job with no `argv` + fake `podman` in `PATH` asserts `lines[0] == f"podman stop --timeout 5 {runner.container_name(job_id)}"`.
  5. `tests/test_daemon.py:177-187`: `service.name_container` for `podman run` and non-container argv stays identical.
  6. `tests/test_doctor.py:41-51`: `expected_ids` subset (`python_version`, `tool_uv`, `tool_git`, `workspace_ready`, `container_runtime`, `hardware_accelerator`, `train_engine`, `model_cache`) stays present.
  7. `tests/test_remote.py:521-586, 589-649, 672-684, 1118-1136, 1205-1234, 1935-1962`: remote helpers default `engine="podman"` and keep positional signatures; `PROBE_SCRIPT` / `_parse_probe_output` keep 4-field and 7-field compatibility.
  8. `tests/test_dispatch.py:62-80, 124-129`: `FakeRemote` omits `engine`/`build_args` kwargs and does not stub `probe_environment`/`ensure_remote_managed_venv` → Task 4 updates `FakeRemote`.
  9. `tests/test_orchestrate.py:238-243`: `_check_hardware_remote` / `_check_image` are monkeypatched as `lambda *_a:` (positional only) → keep 3-positional-arg call signatures.
  10. `tests/test_chat_contract.py` & `tests/test_chat_job_report.py:474-494`: no exact count assertion on `TOOL_REGISTRY` / `EXECUTOR_KEYS`; adding optional `EXEC_RUNTIME_PLAN` in `Executors.as_mapping()` preserves existing tests.
  11. `web/scripts/check_m3a_cloud.mjs:344-348`: scans from first `.cloud-m3a-` to EOF of `web/src/styles.css` for raw colors (`#hex`, `rgb()`, `rgba()`, `hsl()`, `hsla()`) → `.cloud-m3b-*` MUST use CSS tokens only.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline from `AGENTS.md §1.1`, 2026-12-27: 1359 passed, 2 VM baseline failures + 1 timing flake passing solo, 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs && node web/scripts/check_m2c_chat.mjs && node web/scripts/check_m3a_cloud.mjs && node web/scripts/check_m3b_runtime.mjs`.

## Review Focus

1. **Task 1 (`container.py` + GPU Dockerfile):** `detect_engine` calls `podman()` before checking Docker so monkeypatches stay green; Docker puts `--user uid:gid` after `--rm` (`hasattr(os, "getuid")`), uses `--gpus all` / `--gpus device=<ids>`, `docker image inspect` exit-0 check, `RepoDigests[0]` with `.Id` fallback, `docker stop --time`; `validate_build_args` enforces strict key allowlist + PyTorch HTTPS URL allowlist + zero control/meta chars; Dockerfile uses `ARG TORCH_VERSION=2.15.0`, `ARG TORCH_INDEX_URL=""`, `ARG INSTALL_FLASH_ATTN=0` (`--only-binary=flash-attn`).
2. **Task 2 (`core/runtime_plan.py`):** pure Pydantic v2 `Strict` models; zero reverse imports and zero engine literals (`engine_cli_present`); `select_cuda_wheel` maps `>=13.0` (`2.15.0`, PyPI default), `12.4–12.9` (`cu124`), `12.1–12.3` (`cu121`), `11.8–12.0` (`cu118`), `<11.8` fails closed (`EXIT_PREFLIGHT = 10`); `decide_execution_plan` covers all 6 branches with explicit `mode="container"` fail-closed (`EXIT_NO_RUNTIME = 16`); `collect_local_environment` uses bounded timeouts and leaks zero exceptions.
3. **Task 3 (`runner.py`, `doctor.py`, `supervisor/{service,worker}.py`):** `RuntimeSettings` reads `engine` + `mode_explicit` from frozen `spec.py:167-180`; `running_container_ids` queries available Podman and Docker; `worker._argv` passes detected engine; `service.name_container` recognizes `podman` and `docker`; `_run_container_stop` reads `job.argv[0]` or `detect_engine` using `--timeout` (`podman`) / `--time` (`docker`); `doctor` treats Docker as first-class and adds `runtime_plan` check.
4. **Task 4 (`deploy/{remote,dispatch,orchestrate}.py`):** separate `ENV_PROBE_SCRIPT` + `probe_environment()` (leaving `PROBE_SCRIPT` intact); remote container functions default `engine="podman"` with validated `build_args` + `shlex.quote`; `ensure_remote_managed_venv` checks disk + allowlisted `torch_index_url`, pins versions, skips when `not needs_venv_bootstrap`; `dispatch_train` persists `"execution_plan"` in `remote.json` and branches cleanly; `orchestrate` keeps 3-arg `_check_hardware_remote` / `_check_image` and passes `IMAGE_DIGEST` for `managed_venv`.
5. **Task 5 (`routes_targets.py`, `agent/tools.py`, `planner.py`, `api/app.py`, `cli/main.py`):** read-only `GET /api/targets/{alias}/runtime-plan` and `GET /api/runtime/plan` returning scrubbed `{environment, plan}`; read-only L1 tool `runtime.plan` with `EXEC_RUNTIME_PLAN` callback (`setdefault` in `api/app.py` and `cli/main.py`), zero shell, zero `deploy` import in `tools.py`.
6. **Task 6 (`web/`):** zero-import erasable-TS `m3b_helpers.ts`; `import type` in `api.ts`; compact `<RuntimePlanCard />` inside `TargetsPanel.tsx` (`<= 50L / <= 5P` per function, auto-refresh after test + manual probe button); token-only `.cloud-m3b-*` CSS after `styles.css:6432`; 13th check script `web/scripts/check_m3b_runtime.mjs`.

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
- `validate_build_args(build_args: Mapping[str, str] | None) -> dict[str, str]` (enforces `ALLOWED_BUILD_ARGS`, `ALLOWED_TORCH_INDEX_URLS`, version regex `^[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:\+[a-z0-9]+)?$`, `INSTALL_FLASH_ATTN in {"0", "1"}`, no control/shell metacharacters; raises `EXIT_CONFIG = 2`).
- `normalize_digest(raw: str) -> str | None` (strips `repo@` prefix from Docker `RepoDigests[0]`, accepts `sha256:...`).
- `detect_engine(preferred: ContainerEngine | None = None) -> ContainerEngine` (tries preferred first; checks `"podman"` via `podman()` catching `FtwError` so monkeypatches stay active on Docker-only hosts; falls back to the other engine; raises `FtwError(..., code=EXIT_NO_RUNTIME)` when neither works).
- `runtime_binary(engine: ContainerEngine | None = None) -> str`.
- `image_exists(image: str = IMAGE, *, engine: ContainerEngine | None = None) -> bool` (Podman: `image exists`; Docker: `image inspect`, exit 0).
- `build_image(image: str = IMAGE, *, engine: ContainerEngine | None = None, build_args: Mapping[str, str] | None = None) -> str` (validates and appends `--build-arg KEY=VAL`).
- `image_digest(image: str = IMAGE, *, engine: ContainerEngine | None = None) -> str | None` (Podman: `{{.Digest}}`; Docker: `{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}` piped through `normalize_digest`).
- `gpu_args(gpu: str, *, host_is_linux: bool | None = None, cdi_spec_dir: str | None = None, engine: ContainerEngine = "podman") -> list[str]` (Docker: `["--gpus", "all"]` or `["--gpus", f"device={gpu}"]`; Podman: CDI unchanged).
- `run_args(mount_source: str, extra_args: list[str], *, engine: ContainerEngine = "podman") -> list[str]` (Podman: `--rm`, `--userns=keep-id`; Docker: `--rm`, plus `--user {uid}:{gid}` when `hasattr(os, "getuid") and hasattr(os, "getgid")`, placed **after** `--rm`).
- `stop_args(engine: ContainerEngine, name: str, grace_s: int) -> list[str]` (Podman: `["stop", "--timeout", ...]`; Docker: `["stop", "--time", ...]`).
- `build_command(project_dir: Path, image: str = IMAGE, gpu: str = "", *, engine: ContainerEngine | None = None) -> list[str]`.
- `train_command(project_dir: Path, recipe_path: Path, image: str = IMAGE, gpu: str = "", *, options: ContainerTrainOptions | None = None, engine: ContainerEngine | None = None) -> list[str]`.

- [ ] **Step 1: Add failing unit tests in `tests/test_container.py` and `tests/test_container_digest.py`**
  - Verify `detect_engine` honors `preferred`, respects `monkeypatch.setattr(container, "podman", ...)` on Docker-only hosts, and falls back to Docker when Podman is absent.
  - Verify Docker `build_command` places `--user uid:gid` after `--rm` (`argv[1:3] == ["run", "--rm"]`), omits `--userns=keep-id`, and omits `--user` when `os.getuid` is absent.
  - Verify Docker `gpu_args("all")` / `gpu_args("0,1")` emits `--gpus all` / `--gpus device=0,1`, and `stop_args` emits `--timeout` vs `--time`.
  - Verify `image_exists`, `image_digest` (`RepoDigests[0]` normalization and `.Id` fallback), and `validate_build_args` (valid keys/URLs pass; unknown key, non-allowlisted URL, control char, bad `TORCH_VERSION`, bad `INSTALL_FLASH_ATTN` raise `EXIT_CONFIG = 2`).
- [ ] **Step 2: Implement dual-engine support in `src/ftflow/adapters/container.py`**
  - Keep every helper `<= 50` lines and `<= 5` params (keep `build_command` / `train_command` compatible with existing positional args).
- [ ] **Step 3: Parameterize `docker/ftflow-train-gpu.Dockerfile`**
  - Add `ARG TORCH_VERSION=2.15.0`, `ARG TORCH_INDEX_URL=""`, `ARG INSTALL_FLASH_ATTN=0`.
  - Conditional `--index-url` only when `TORCH_INDEX_URL` is non-empty; conditional `flash-attn==2.8.3` with `--only-binary=flash-attn` only when `INSTALL_FLASH_ATTN=1`.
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
- `TargetEnvironment(Strict)` with fields: `os_name`, `arch`, `driver_version`, `cuda_max_version`, `gpu_name`, `gpu_count`, `compute_capability`, `podman_available`, `podman_working`, `docker_available`, `docker_working`, `in_container_instance`, `python_executable`, `python_version`, `torch_version`, `torch_cuda_version`, `engine_cli_present`, `managed_venv_exists`, `managed_venv_python`, `disk_free_gb`, `source: Literal["local", "remote"] = "local"`.
- `CudaWheelSpec(Strict)`: `cuda_tag`, `torch_version`, `torch_index_url`, `install_flash_attn: bool = False`, `attention_backend: Literal["sdpa", "flash_attn"] = "sdpa"`.
- `ExecutionPlan(Strict)`: `mode: Literal["container", "managed_venv", "host"]`, `engine: Literal["podman", "docker"] | None = None`, `image: str | None = None`, `build_args: dict[str, str] = {}`, `cuda_wheel: CudaWheelSpec | None = None`, `python_executable: str | None = None`, `needs_venv_bootstrap: bool = False`, `fallback_used: bool = False`, `reasons: list[str] = []`.
- `@dataclass(frozen=True) class PlanOptions`: `requested_mode: Literal["auto", "container", "host"] = "auto"`, `preferred_engine: Literal["podman", "docker"] = "podman"`, `image: str | None = None`, `gpu: str = "all"`, `allow_flash_attn: bool = False`.
- `CUDA_WHEEL_TABLE` + `select_cuda_wheel(cuda_max_version: str | None, compute_capability: float | None = None, *, accelerator: str = "cuda", allow_flash_attn: bool = False) -> CudaWheelSpec | None`:
  - `>= (13, 0)` → `cu130`, `torch_version="2.15.0"`, `torch_index_url=""` (PyPI default, matches Dockerfile measured CUDA 13).
  - `(12, 4)–(12, 9)` → `cu124`, `https://download.pytorch.org/whl/cu124`.
  - `(12, 1)–(12, 3)` → `cu121`, `https://download.pytorch.org/whl/cu121`.
  - `(11, 8)–(12, 0)` → `cu118`, `https://download.pytorch.org/whl/cu118`.
  - `< (11, 8)` → raise `FtwError(..., code=EXIT_PREFLIGHT)`.
  - Mark non-`cu130` `torch_version` constants explicitly as requiring real GPU host verification (zero invented SHA-256 digests).
- `decide_execution_plan(env: TargetEnvironment, options: PlanOptions | None = None) -> ExecutionPlan`.
- `collect_local_environment() -> TargetEnvironment` (reuses `hardware.collect_local()`, bounded `timeout=5` `podman info` / `docker info`, checks `/.dockerenv` and `/run/.containerenv`, checks `~/.ftflow/venv/bin/python`, never raises on missing binaries; checks engine CLI neutrally via `shutil.which` without hardcoding engine literals in `core/`).
  - **Fitness check note:** Do NOT write `"llamafactory"` or `"unsloth"` anywhere in `src/ftflow/core/runtime_plan.py`! For local CLI detection, accept an optional `engine_cli_present: bool | None = None` parameter on `collect_local_environment` (default `False` or probed via an injected callback registered by `adapters` / `api` / `cli`, or read `os.environ.get("FTFLOW_TRAIN_BINARY")` when set).

- [ ] **Step 1: Write failing unit tests in `tests/test_runtime_plan.py`**
  - Cover all `select_cuda_wheel` buckets (`13.4`, `13.0`, `12.8`, `12.4`, `12.2`, `11.8`, `11.7` fail-closed `EXIT_PREFLIGHT = 10`, `None`, non-CUDA, `allow_flash_attn` gated on `compute_capability >= 8.0`).
  - Cover all `decide_execution_plan` scenarios: preferred working engine, preferred→fallback engine (`fallback_used=True`), no-nested-Docker cloud container instance (`managed_venv` reuse vs bootstrap), macOS/MPS (`host`), explicit `requested_mode="host"`, explicit `requested_mode="container"` with no working daemon (fail-closed `EXIT_NO_RUNTIME = 16`).
  - Cover `collect_local_environment` tolerating missing binaries / timeouts / corrupt outputs.
- [ ] **Step 2: Implement `src/ftflow/core/runtime_plan.py`**
- [ ] **Step 3: Run targeted tests + `scripts/fitness_check.sh`**
  - `uv run pytest tests/test_runtime_plan.py -q && bash scripts/fitness_check.sh`
- [ ] **Step 4: Commit**
  - `git add src/ftflow/core/runtime_plan.py tests/test_runtime_plan.py`
  - `git commit -m "feat(core): 新增纯领域 runtime_plan 动态运行与 CUDA 选型器"`

---

### Task 3: Control Plane, Doctor & Local Supervisor Dual-Engine Wiring

**Files:**
- Modify: `src/ftflow/core/runner.py:92-113, 161-181, 231-246, 279-294, 426-449, 641-657`
- Modify: `src/ftflow/core/doctor.py:203-223` (plus add read-only `runtime_plan` check)
- Modify: `src/ftflow/supervisor/worker.py:71-101`
- Modify: `src/ftflow/supervisor/service.py:282-288, 497-549`
- Modify: `tests/test_runtime_mode.py`, `tests/test_doctor.py`, `tests/test_supervisor_lifecycle.py`, `tests/test_daemon.py`

**Interfaces & Details:**
- `RuntimeSettings`: add `engine: Literal["podman", "docker"] = "podman"` and `mode_explicit: bool = False`, read from `project.runtime.engine` (`core/spec.py:169`) and `"mode" in runtime.model_fields_set`.
- `runner.py`: pass `engine = container.detect_engine(settings.engine)` in `describe_build`, `describe_train`, `_train_argv`; `running_container_ids()` queries both `podman` and `docker` when available (bounded by `PODMAN_TIMEOUT_S = 10`).
- `worker.py`: `_argv` resolves `engine = container.detect_engine(settings.engine)` and passes `engine=engine` into `container.train_command` / `container.build_command`.
- `service.py`: `name_container` recognizes both `"podman"` and `"docker"` in `Path(argv[0]).name`; `_stop_container_gracefully` derives engine from `job.argv[0]` if present else `container.detect_engine()` and calls `_run_container_stop` with `--timeout` (`podman`) or `--time` (`docker`), preserving `tests/test_supervisor_lifecycle.py:507`.
- `doctor.py`: `_check_container_runtime` reports both Podman and Docker as first-class supported runtimes (daemon status via `runtime_plan.collect_local_environment()` or bounded `info` check); add `_check_runtime_plan()` emitting check id `"runtime_plan"` without dropping any existing check id (`tests/test_doctor.py:41-51`).

- [ ] **Step 1: Add failing tests**
  - `test_runtime_mode.py`: `engine: docker` in `project.yaml` produces Docker argv with `--user` after `--rm`.
  - `test_supervisor_lifecycle.py`: Docker `argv` job calls `docker stop --time 5 <name>` while existing Podman test (`:507`) stays untouched and green.
  - `test_daemon.py`: `name_container` inserts `--name` for `docker run`.
  - `test_doctor.py`: Docker-only host reports first-class Docker support (no "默认容器运行时为 podman") and includes `"runtime_plan"` check; CUDA `< 11.8` emits warn/error.
- [ ] **Step 2: Update `runner.py`, `worker.py`, `service.py`, `doctor.py`**
- [ ] **Step 3: Run targeted tests**
  - `uv run pytest tests/test_runtime_mode.py tests/test_doctor.py tests/test_supervisor_lifecycle.py tests/test_daemon.py -q`
- [ ] **Step 4: Commit**
  - `git add src/ftflow/core/runner.py src/ftflow/core/doctor.py src/ftflow/supervisor/worker.py src/ftflow/supervisor/service.py tests/test_runtime_mode.py tests/test_doctor.py tests/test_supervisor_lifecycle.py tests/test_daemon.py`
  - `git commit -m "feat(runner,supervisor,doctor): 适配双容器引擎与 runtime_plan 体检项"`

---

### Task 4: Remote Environment Probe, Parameterized Remote Docker/Podman & Managed Venv

**Files:**
- Modify: `src/ftflow/deploy/remote.py` (`ENV_PROBE_SCRIPT`, `probe_environment`, `ensure_remote_managed_venv`, and `engine`/`build_args` on `:2012-2214`)
- Modify: `src/ftflow/deploy/dispatch.py:100-164, 370-436`
- Modify: `src/ftflow/deploy/orchestrate.py:195-235`
- Modify: `tests/test_remote.py`, `tests/test_dispatch.py` (`FakeRemote`), `tests/test_orchestrate.py`

**Interfaces & Details:**
- Keep `PROBE_SCRIPT` (`:121-129`) and `_parse_probe_output` (`:992-1016`) intact for `tests/test_remote.py:1935-1962`.
- Add `ENV_PROBE_SCRIPT` and `probe_environment(root: Path, alias: str) -> TargetEnvironment` (single SSH round-trip parsing OS, arch, NVIDIA driver, max CUDA, GPU name/count/CC, `podman` & `docker` CLI + `timeout 5 ... info`, `/.dockerenv` / `/run/.containerenv`, Python path/version, torch/CUDA, engine CLI presence, `~/.ftflow/venv/bin/python`, free disk GB).
- Parameterize `remote_image_digest`, `build_remote_image`, `ensure_remote_image`, `_gpu_probe`, `gpu_plan`, `container_train_argv` with keyword-only `engine: str = "podman"` (and `build_args: Mapping[str, str] | None = None` on `build_remote_image` / `ensure_remote_image`), validating `engine` and `build_args` and quoting every remote shell argument via `shlex.quote`.
- Add `MIN_MANAGED_VENV_DISK_GB = 10` and `ensure_remote_managed_venv(target: dict[str, Any], plan: ExecutionPlan) -> str`: skips install when `not plan.needs_venv_bootstrap`; checks disk and allowlisted `torch_index_url` before install; creates `~/.ftflow/venv` and installs pinned `torch==<validated>`, `llamafactory==0.9.5`, `bitsandbytes==0.51.0`, `modelscope==1.40.2` (zero unvalidated interpolation).
- `dispatch.dispatch_train`: after acquiring locks and checking busy alias, probes environment, computes `ExecutionPlan`, saves `"execution_plan"` in `run_dir/remote.json`, branches `container` (using `plan.engine` & `plan.build_args`) vs `managed_venv` (`ensure_remote_managed_venv`, `plan.python_executable`, `PATH_PREFIX`) vs `host`. Update `FakeRemote` in `tests/test_dispatch.py` to accept optional `engine`/`build_args` and stub `probe_environment`/`ensure_remote_managed_venv`.
- `orchestrate.py`: keep 3-positional-arg `_check_hardware_remote(root, alias, project_dir)` and `_check_image(root, alias, project_dir)` (`tests/test_orchestrate.py:239, 242`); when `plan.mode == "managed_venv"`, `_check_hardware_remote` reports managed venv fallback and `_check_image` returns `Check("IMAGE_DIGEST", True, "托管隔离 venv 模式不经镜像（n/a）")`.

- [ ] **Step 1: Add failing tests in `tests/test_remote.py`, `tests/test_dispatch.py`, `tests/test_orchestrate.py`**
  - `test_remote.py`: `probe_environment` parsing (Docker host, no-nested-Docker cloud container with/without venv, corrupt fields), Docker `remote_image_digest`/`build_remote_image`/`ensure_remote_image`/`gpu_plan`/`container_train_argv` with `build_args` quoting & rejection, `ensure_remote_managed_venv` (reuse skip, bootstrap install, low-disk fail-closed, bad URL fail-closed).
  - `test_dispatch.py`: update `FakeRemote`, add Docker `dispatch_train` test and `managed_venv` `dispatch_train` test verifying `"execution_plan"` saved in `remote.json`, `PATH_PREFIX`, and `ensure_remote_managed_venv` called only when `needs_venv_bootstrap=True`.
  - `test_orchestrate.py`: verify `managed_venv` target passes `IMAGE_DIGEST` cleanly while keeping existing 3-arg monkeypatch test green.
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
- Modify: `src/ftflow/agent/planner.py:1765-1785` (add optional `runtime_plan: Any = None` to `Executors`)
- Modify: `src/ftflow/cli/main.py:2727-2730` (wire `EXEC_RUNTIME_PLAN` with `setdefault`)
- Modify: `tests/test_api_targets.py`, `tests/test_agent_tools_chat.py`

**Interfaces & Details:**
- `routes_targets.py`:
  - `GET /api/targets/{alias}/runtime-plan` (optional `project: str | None = None` validated with `workspace.PROJECT_NAME_PATTERN`): calls `remote.probe_environment(root, alias)` + `runtime_plan.decide_execution_plan(env, opts)`, returns `scrub_obj(root, {"environment": env.model_dump(), "plan": plan.model_dump()})`.
  - `GET /api/runtime/plan` (optional `project: str | None = None`): calls `runtime_plan.collect_local_environment()` + `runtime_plan.decide_execution_plan(env, opts)`, returns scrubbed `{environment, plan}`.
  - Helper `_plan_options_for_project(root, project)` reads `project.runtime` when `project` is given and returns `runtime_plan.PlanOptions(...)`; invalid/unknown project returns `404`/`422` Problem.
- `agent/tools.py`:
  - `TOOL_RUNTIME_PLAN = "runtime.plan"` (`tier="L1"`), `EXEC_RUNTIME_PLAN = "runtime_plan"`, added to `EXECUTOR_KEYS`.
  - `RuntimePlanParams(BaseModel, extra="forbid")`: `target: str = "local"`, `project: Annotated[str | None, StringConstraints(pattern=PROJECT_NAME)] = None`.
  - `_runtime_plan` uses `executors.get(EXEC_RUNTIME_PLAN)` when provided (or `runtime_plan.collect_local_environment()` when `target == "local"`), returning `{"target", "environment", "plan"}` with zero shell execution and zero `deploy` imports.
- `api/app.py` and `cli/main.py`: register `_runtime_plan_adapter(ws_root, target, project)` via `executors_map.setdefault(tools.EXEC_RUNTIME_PLAN, ...)` matching `EXEC_LIST_TARGETS` / `EXEC_PREFLIGHT_REMOTE`.

- [ ] **Step 1: Add failing tests in `tests/test_api_targets.py` and `tests/test_agent_tools_chat.py`**
  - Verify `GET /api/targets/{alias}/runtime-plan` (with and without `project`, invalid alias/project, `FtwError` mapping, scrubbed paths) and `GET /api/runtime/plan`.
  - Verify `runtime.plan` tool (`extra="forbid"`, L1 read-only, local default without executor, remote via `EXEC_RUNTIME_PLAN`, missing remote executor raises `EXIT_CONFIG`).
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
- Modify: `web/src/components/TargetsPanel.tsx` (add compact `<RuntimePlanCard />`, wire on-demand probe + auto-refresh after test)
- Modify: `web/src/styles.css` (append token-only `.cloud-m3b-*` after `:6432`)
- Create: `web/scripts/check_m3b_runtime.mjs`

**Interfaces & Details:**
- `web/src/lib/m3b_helpers.ts`: zero `import` / `export ... from`, Node 22 erasable TS only. Exports:
  - `ExecutionMode`, `RuntimeEngine`, `CudaWheelLike`, `ExecutionPlanLike`, `RuntimeBadgeTone`
  - `formatExecutionModeBadge(plan)` (`"Docker"` / `"Podman"` / `"托管隔离 venv"` / `"本机宿主"`)
  - `formatCudaWheelSummary(wheel)` (e.g. `"CUDA cu124 · PyTorch 2.x · sdpa"` or `"无 CUDA 需求"`)
  - `shouldShowBootstrapNotice(plan)` (`plan.mode === "managed_venv" && plan.needs_venv_bootstrap === true`)
  - `formatPlanReasons(reasons)` (clean non-empty strings)
  - `planBadgeTone(plan)` (`"ok"` / `"warn"` / `"muted"`)
- `web/src/lib/api.ts`: `import type` from `./m3b_helpers`; add `TargetEnvironment`, `CudaWheelSpec`, `ExecutionPlan`, `RuntimePlanResponse`, `fetchTargetRuntimePlan(token, alias, project?)`, `fetchLocalRuntimePlan(token, project?)`.
- `web/src/components/TargetsPanel.tsx`: add `<RuntimePlanCard />` ("动态运行方案") using `.cloud-m3b-*` classes; keep all functions `<= 50` lines and `<= 5` params; zero `any`, zero raw colors, zero `window.confirm`, zero `<a href>`, zero bare `✓`/`✗`.
- `web/src/styles.css`: append token-only `.cloud-m3b-*` rules after EOF (`:6432`) — zero `#hex`/`rgb()`/`rgba()`/`hsl()`/`hsla()` (keeps `check_m3a_cloud.mjs:344-348` green!).
- `web/scripts/check_m3b_runtime.mjs`: 13th check script testing `m3b_helpers.ts` runtime assertions, zero-import/erasable-TS purity, `api.ts` `import type` & symbols, `TargetsPanel.tsx` hygiene, and `.cloud-m3b-*` CSS coverage & token purity.

- [ ] **Step 1: Write `web/src/lib/m3b_helpers.ts` and `web/scripts/check_m3b_runtime.mjs`**
- [ ] **Step 2: Add types/fetchers to `web/src/lib/api.ts`, `<RuntimePlanCard />` to `TargetsPanel.tsx`, and `.cloud-m3b-*` tokens to `styles.css`**
- [ ] **Step 3: Run full frontend gate**
  - `pnpm -C web build`
  - Run all 13 `node web/scripts/check_*.mjs` scripts (including `check_m3a_cloud.mjs` and `check_m3b_runtime.mjs`).
- [ ] **Step 4: Run full backend gate**
  - `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Verify zero frozen files touched & commit**
  - `git add web/src/lib/m3b_helpers.ts web/src/lib/api.ts web/src/components/TargetsPanel.tsx web/src/styles.css web/scripts/check_m3b_runtime.mjs`
  - `git commit -m "feat(web,targets): 新增动态运行方案卡片、m3b_helpers 与 check_m3b_runtime 自检"`
